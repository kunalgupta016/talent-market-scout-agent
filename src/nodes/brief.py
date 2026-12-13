"""Step 5: Generate the structured MarketBrief (JSON + Markdown)."""

from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import HIGH_CONFIDENCE_MIN, MEDIUM_CONFIDENCE_MIN, invoke_structured_with_retry
from src.schemas import MarketBrief
from src.state import ScoutState


def render_markdown_brief(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic model as clean, client-ready Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook}` — {brief.hiring_outlook_reason}",
        "",
        "## Key Market Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **[{ins.category.upper()}]** ({ins.confidence} confidence · {ins.supporting_postings} postings): "
            f"{ins.finding}"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead)}",
            "",
            "## Run Notes & Methodology",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
            f"- **Search Broadening Retries Used:** {brief.run_notes.search_retries_used}/2",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions & Answers:**")
        for i, q in enumerate(brief.run_notes.questions_asked):
            ans = (
                brief.run_notes.answers_given[i]
                if i < len(brief.run_notes.answers_given)
                else "No answer provided"
            )
            lines.append(f"  - *Q:* {q} → *A:* {ans}")
    else:
        lines.append("- **Clarifying Questions:** None (request was already clear).")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Caveats:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines)


def write_brief_node(state: ScoutState) -> dict[str, Any]:
    """Synthesize batch analyses and deterministic stats into a structured MarketBrief."""
    req = state["hiring_request"]
    postings = state.get("postings") or []
    batches = state.get("batch_analyses") or []
    comp_stats = state.get("compensation_stats") or {}
    questions = state.get("clarifying_questions") or []
    answers = state.get("clarification_answers") or []
    retries = state.get("retry_count", 0)
    api_errors = state.get("api_errors") or []

    # Merge skill counts and top employers deterministically across batches
    skill_counter: Counter[str] = Counter()
    employer_counter: Counter[str] = Counter()
    recency_notes: list[str] = []
    observations: list[str] = []

    for b in batches:
        for sc in b.skills:
            skill_counter[sc.skill] += sc.count
        for emp in b.top_employers:
            if emp and emp.lower() != "unknown":
                employer_counter[emp] += 1
        if b.recency_summary:
            recency_notes.append(b.recency_summary)
        observations.extend(b.notable_observations)

    top_skills = skill_counter.most_common(15)
    top_employers = [emp for emp, _ in employer_counter.most_common(8)]

    system_prompt = (
        "You are a senior Customer Success Manager at Joveo writing an evidence-backed "
        "Talent Market Brief for a client.\n"
        "Strict rules:\n"
        f"- Confidence thresholds: High (>= {HIGH_CONFIDENCE_MIN} supporting postings), "
        f"Medium ({MEDIUM_CONFIDENCE_MIN}-{HIGH_CONFIDENCE_MIN - 1} postings), "
        f"Low (< {MEDIUM_CONFIDENCE_MIN} postings).\n"
        "- Include at least 3 insights covering demand, compensation, and skills.\n"
        "- Every number in your brief MUST trace back to the provided data. "
        "If salary data is missing or thin, state that honestly and tag confidence as Low.\n"
        "- If search retries were used up and postings are still low, mention it in RunNotes.assumptions.\n"
        "- Choose exactly one hiring_outlook: 'Favourable', 'Competitive', or 'Hard to fill'."
    )

    data_payload = (
        f"Role: {req.role}\n"
        f"Location: {req.location}\n"
        f"Seniority: {req.seniority}\n"
        f"Work mode: {req.work_mode}\n"
        f"Total deduplicated postings analysed: {len(postings)}\n"
        f"Search retries used: {retries}/2\n"
        f"Compensation stats (exact): {comp_stats}\n"
        f"Top skills (skill, posting_count): {top_skills}\n"
        f"Top hiring employers: {top_employers}\n"
        f"Recency summaries: {recency_notes}\n"
        f"Batch observations: {observations[:10]}\n"
        f"Clarifying questions asked: {questions}\n"
        f"Clarification answers given: {answers}\n"
        f"API warnings/errors: {api_errors}\n"
    )

    brief: MarketBrief = invoke_structured_with_retry(
        MarketBrief,
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=data_payload),
        ],
    )

    # Enforce exact audit counts in RunNotes so they are always 100% accurate
    brief.run_notes.postings_analysed = len(postings)
    brief.run_notes.search_retries_used = retries
    brief.run_notes.questions_asked = questions
    brief.run_notes.answers_given = answers

    md = render_markdown_brief(brief)
    return {
        "market_brief": brief,
        "markdown_brief": md,
    }
