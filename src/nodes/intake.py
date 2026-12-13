"""Step 1 (Intake) and Step 2 (Human-in-the-loop Clarification) nodes."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from src.config import invoke_structured_with_retry
from src.schemas import ClarityAssessment, HiringRequest
from src.state import ScoutState


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Parse the raw hiring request and assess whether clarification is needed."""
    raw = state["raw_request"]

    # 1. Extract structured HiringRequest
    hiring_req: HiringRequest = invoke_structured_with_retry(
        HiringRequest,
        [
            SystemMessage(
                content=(
                    "Extract the hiring request details from the user's input. "
                    "Infer currency from location if obvious (e.g., India -> INR, US -> USD, UK -> GBP), "
                    "otherwise default to USD."
                )
            ),
            HumanMessage(content=raw),
        ],
    )

    # 2. Assess clarity for Step 2 HITL routing
    clarity: ClarityAssessment = invoke_structured_with_retry(
        ClarityAssessment,
        [
            SystemMessage(
                content=(
                    "You are a recruiting intake specialist. Decide if this hiring request is "
                    "specific enough to search job boards effectively.\n"
                    "Mark is_clear=False and ask 1-3 short, targeted questions ONLY when:\n"
                    "- The role is generic/ambiguous (e.g., 'Engineer', 'Manager', 'Analyst' without domain), OR\n"
                    "- The location is too broad or ambiguous (e.g., a whole large state like 'Texas' when a city may matter, or missing location).\n"
                    "Mark is_clear=True with questions=[] if both role and location are reasonably clear "
                    "(e.g., 'Data Analyst, Bangalore' or 'Senior Backend Engineer, Austin TX')."
                )
            ),
            HumanMessage(content=f"Raw request: {raw}\nParsed: {hiring_req.model_dump_json()}"),
        ],
    )

    return {
        "hiring_request": hiring_req,
        "is_clear": clarity.is_clear,
        "clarity_reason": clarity.reason,
        "clarifying_questions": clarity.questions[:3],
        "clarification_answers": [],
        "retry_count": 0,
        "postings": [],
        "api_errors": [],
        "batch_analyses": [],
    }


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Pause the graph with interrupt() to ask the user 1-3 clarifying questions."""
    questions = state.get("clarifying_questions") or [
        "Could you clarify the specific role specialization and target city/remote preference?"
    ]

    # LangGraph pauses execution here and persists state via the checkpointer.
    # When resumed with Command(resume=answers), `user_response` receives `answers`.
    user_response = interrupt(
        {
            "type": "clarification_needed",
            "reason": state.get("clarity_reason", "The request needs more detail."),
            "questions": questions,
        }
    )

    if isinstance(user_response, list):
        answers = [str(a).strip() for a in user_response]
    elif isinstance(user_response, dict):
        answers = [f"{k}: {v}" for k, v in user_response.items()]
    else:
        answers = [str(user_response).strip()]

    # Re-parse HiringRequest incorporating the user's answers
    qa_text = "\n".join(
        f"Q: {q}\nA: {answers[i] if i < len(answers) else '(no answer provided)'}"
        for i, q in enumerate(questions)
    )

    updated_req: HiringRequest = invoke_structured_with_retry(
        HiringRequest,
        [
            SystemMessage(
                content=(
                    "Update the HiringRequest using the original request and the user's clarification answers. "
                    "If the user gave a vague answer, keep sensible defaults so the search can proceed."
                )
            ),
            HumanMessage(
                content=(
                    f"Original request: {state['raw_request']}\n"
                    f"Previous parsed request: {state['hiring_request'].model_dump_json() if state.get('hiring_request') else '{}'}\n"
                    f"Clarifications:\n{qa_text}"
                )
            ),
        ],
    )

    return {
        "hiring_request": updated_req,
        "clarification_answers": answers,
        "is_clear": True,
    }
