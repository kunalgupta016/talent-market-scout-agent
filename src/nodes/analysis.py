"""Step 4: Parallel batched market analysis and deterministic compensation stats."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import invoke_structured_with_retry
from src.schemas import BatchAnalysis, JobPosting
from src.state import ScoutState
from src.tools.normalizer import compute_compensation_stats


def analyse_batch_node(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze a single batch of job postings (invoked in parallel via LangGraph Send).

    Extracts:
    - Top hiring employers in the batch
    - Recency summary
    - Canonicalized skills counted once per posting (e.g., 'Postgres' -> 'PostgreSQL')
    """
    batch: list[JobPosting] = payload.get("batch", [])
    role: str = payload.get("role", "Unknown Role")
    location: str = payload.get("location", "Unknown Location")

    if not batch:
        return {
            "batch_analyses": [
                BatchAnalysis(
                    batch_size=0,
                    top_employers=[],
                    recency_summary="No postings available in this batch.",
                    skills=[],
                    notable_observations=[],
                )
            ]
        }

    # Format postings compactly so 50 postings easily fit inside the context window
    lines: list[str] = []
    for idx, p in enumerate(batch, start=1):
        sal_info = (
            f"{p.salary_min_annual}-{p.salary_max_annual} {p.currency}/yr"
            if (p.salary_min_annual or p.salary_max_annual)
            else "undisclosed"
        )
        lines.append(
            f"[{idx}] Title: {p.title} | Company: {p.company} | Location: {p.location} | "
            f"Date: {p.created_at or 'unknown'} | Pay: {sal_info}\n"
            f"    Snippet: {p.description[:500]}"
        )

    analysis: BatchAnalysis = invoke_structured_with_retry(
        BatchAnalysis,
        [
            SystemMessage(
                content=(
                    "You are a labor market analyst. Analyze this batch of job postings.\n"
                    "Rules:\n"
                    "1. Count each skill AT MOST ONCE per posting.\n"
                    "2. Merge spelling variants into one canonical name "
                    "(e.g., 'Postgres' and 'PostgreSQL' -> 'PostgreSQL'; 'JS' -> 'JavaScript'; 'K8s' -> 'Kubernetes').\n"
                    "3. List top hiring employers by frequency in this batch.\n"
                    "4. Summarize how recent the postings are based on the Date fields."
                )
            ),
            HumanMessage(
                content=(
                    f"Target role: {role} | Location: {location}\n"
                    f"Batch size: {len(batch)}\n\n" + "\n".join(lines)
                )
            ),
        ],
    )
    analysis.batch_size = len(batch)

    return {"batch_analyses": [analysis]}


def merge_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Compute exact deterministic compensation stats across all postings."""
    postings = state.get("postings") or []
    req = state.get("hiring_request")
    target_currency = req.currency if req else "USD"
    comp_stats = compute_compensation_stats(postings, target_currency=target_currency)

    return {"compensation_stats": comp_stats}
