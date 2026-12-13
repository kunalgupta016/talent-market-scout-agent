"""LangGraph StateGraph wiring for the Talent Market Scout Agent."""

from typing import Union

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.config import BATCH_SIZE, MAX_SEARCH_RETRIES, MIN_POSTINGS_THRESHOLD
from src.nodes.analysis import analyse_batch_node, merge_analysis_node
from src.nodes.brief import write_brief_node
from src.nodes.intake import clarify_node, intake_node
from src.nodes.search import broaden_search_node, fetch_postings_node, plan_search_node
from src.state import ScoutState


def route_after_intake(state: ScoutState) -> str:
    """Decision 1: Pause for user clarification or skip straight to search planning."""
    if not state.get("is_clear", True):
        return "clarify"
    return "plan_search"


def route_after_fetch(state: ScoutState) -> Union[str, list[Send]]:
    """Decision 2: Broaden search (max 2 retries) or fan out into parallel batch analysis."""
    postings = state.get("postings") or []
    retries = state.get("retry_count", 0)

    if len(postings) < MIN_POSTINGS_THRESHOLD and retries < MAX_SEARCH_RETRIES:
        return "broaden_search"

    req = state.get("hiring_request")
    role = req.role if req else "Unknown Role"
    location = req.location if req else "Unknown Location"

    if not postings:
        return [Send("analyse_batch", {"batch": [], "role": role, "location": location})]

    # Fan out into parallel batches of BATCH_SIZE (e.g., 50) using LangGraph Send API
    sends: list[Send] = []
    for i in range(0, len(postings), BATCH_SIZE):
        chunk = postings[i : i + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {"batch": chunk, "role": role, "location": location},
            )
        )
    return sends


def build_graph(checkpointer=None):
    """Construct and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    # Register nodes
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("write_brief", write_brief_node)

    # Wire edges
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyse_batch"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)
