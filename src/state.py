"""LangGraph state definition for the Talent Market Scout Agent."""

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages

from src.schemas import (
    BatchAnalysis,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


class ScoutState(TypedDict):
    """Shared typed state passed between all nodes in the LangGraph StateGraph.

    Each field represents a clear stage of the workflow so any interviewer can
    trace how data enters, mutates, pauses, and exits the graph.
    """

    # --- Step 1: Raw & structured intake ---
    raw_request: str
    hiring_request: Optional[HiringRequest]

    # --- Step 2: Human-in-the-loop clarification ---
    is_clear: bool
    clarity_reason: str
    clarifying_questions: list[str]
    clarification_answers: list[str]

    # --- Step 3: Search planning & posting collection ---
    search_plan: Optional[SearchPlan]
    messages: Annotated[list[Any], add_messages]  # Tool-calling conversation history
    postings: list[JobPosting]
    retry_count: int  # Broadening attempts used (max 2)
    api_errors: Annotated[list[str], operator.add]  # Accumulated non-fatal API errors

    # --- Step 4: Batched market analysis ---
    batch_analyses: Annotated[list[BatchAnalysis], operator.add]  # Supports parallel Send merges
    compensation_stats: dict[str, Any]  # Deterministic median / P25-P75 / disclosure rate

    # --- Step 5: Final outputs ---
    market_brief: Optional[MarketBrief]
    markdown_brief: str
