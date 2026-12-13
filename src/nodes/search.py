"""Step 3: Search planning, tool-calling job fetch, deduplication, and broadening."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from src.config import get_llm, invoke_structured_with_retry
from src.schemas import JobPosting, SearchPlan
from src.state import ScoutState
from src.tools.jobs_api import search_jobs
from src.tools.normalizer import deduplicate_postings


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Draft a SearchPlan (title variants, location, country code, date window)."""
    req = state["hiring_request"]

    plan: SearchPlan = invoke_structured_with_retry(
        SearchPlan,
        [
            SystemMessage(
                content=(
                    "Create a focused SearchPlan to gather job postings for market analysis.\n"
                    "- Provide 2 to 4 realistic title_variants (e.g., 'Data Analyst', 'Business Data Analyst').\n"
                    "- Set country_code to a 2-letter ISO code ('in' for India, 'us' for USA, 'gb' for UK, etc.).\n"
                    "- Set max_days_old to 30 and target_postings to 50."
                )
            ),
            HumanMessage(content=f"HiringRequest: {req.model_dump_json()}"),
        ],
    )

    return {"search_plan": plan}


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Use LLM tool-calling with @tool search_jobs, then normalize and deduplicate."""
    llm = get_llm(temperature=0.0).bind_tools([search_jobs])
    plan = state["search_plan"]
    req = state["hiring_request"]

    prompt = (
        f"Fetch job postings using the search_jobs tool for this search plan:\n"
        f"- Title variants: {plan.title_variants}\n"
        f"- Location: {plan.location}\n"
        f"- Country code: {plan.country_code}\n"
        f"- Max days old: {plan.max_days_old}\n"
        f"- Target postings: {plan.target_postings}\n\n"
        f"Call search_jobs for each title variant (up to 4 calls) to gather enough real postings."
    )

    ai_msg = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a job market data collector. Call the search_jobs tool with "
                    "appropriate query, location, country_code, and max_days_old arguments."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    # Safety fallback: if model didn't emit tool calls, construct one from the plan
    if not tool_calls and plan.title_variants:
        tool_calls = [
            {
                "id": "fallback-call-0",
                "name": "search_jobs",
                "args": {
                    "query": plan.title_variants[0],
                    "location": plan.location,
                    "country_code": plan.country_code,
                    "max_days_old": plan.max_days_old,
                    "results_per_page": 50,
                    "page": 1,
                },
            }
        ]

    raw_postings: list[JobPosting] = list(state.get("postings") or [])
    new_errors: list[str] = []
    tool_messages: list[ToolMessage] = []

    for tc in tool_calls[:5]:  # Cap at 5 tool calls per fetch step
        args = tc.get("args", {})
        try:
            result = search_jobs.invoke(args)
            for p_dict in result.get("postings", []):
                raw_postings.append(JobPosting(**p_dict))
            new_errors.extend(result.get("errors", []))
            summary = f"Fetched {result.get('count', 0)} postings from {result.get('sources')}."
        except Exception as exc:
            err_msg = f"Tool execution error for args={args}: {exc}"
            new_errors.append(err_msg)
            summary = err_msg

        tool_messages.append(
            ToolMessage(
                content=summary,
                tool_call_id=tc.get("id", "unknown"),
                name="search_jobs",
            )
        )

    deduped = deduplicate_postings(raw_postings)

    return {
        "messages": [ai_msg, *tool_messages],
        "postings": deduped,
        "api_errors": new_errors,
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Broaden the SearchPlan when too few postings were found (max 2 retries)."""
    current_plan = state["search_plan"]
    next_retry = state.get("retry_count", 0) + 1
    found_count = len(state.get("postings") or [])

    broadened: SearchPlan = invoke_structured_with_retry(
        SearchPlan,
        [
            SystemMessage(
                content=(
                    "The previous job search returned too few postings. Broaden the SearchPlan:\n"
                    "- Use broader or adjacent title_variants (e.g., drop seniority modifiers, add related titles).\n"
                    "- If retry 1: widen location to metro/state or country; if retry 2: include 'Remote'.\n"
                    "- Increase max_days_old (e.g., 60 or 90)."
                )
            ),
            HumanMessage(
                content=(
                    f"Retry attempt: {next_retry} of 2\n"
                    f"Postings found so far: {found_count}\n"
                    f"Previous plan: {current_plan.model_dump_json()}"
                )
            ),
        ],
        temperature=0.2,
    )

    return {
        "search_plan": broadened,
        "retry_count": next_retry,
    }
