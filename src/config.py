"""Configuration and LLM factory for the Talent Market Scout Agent."""

import os
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return the configured LangChain chat model based on environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model_override = os.getenv("LLM_MODEL", "").strip()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_override or "gemini-3.5-flash-lite",
            temperature=temperature,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_override or "gpt-4o-mini",
            temperature=temperature,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_override or "claude-3-5-sonnet-latest",
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Use 'gemini', 'openai', or 'anthropic'."
    )


def invoke_structured_with_retry(
    schema: type[T],
    messages: list[Any],
    temperature: float = 0.0,
    max_attempts: int = 2,
) -> T:
    """Invoke the LLM with a Pydantic schema, retrying on malformed output."""
    structured_llm = get_llm(temperature=temperature).with_structured_output(schema)
    last_exc: Exception | None = None
    for _ in range(max_attempts):
        try:
            return structured_llm.invoke(messages)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(
        f"Structured output failed for {schema.__name__} after {max_attempts} attempts: {last_exc}"
    )


# Thresholds used across nodes (centralized for easy justification in interviews)
MIN_POSTINGS_THRESHOLD = 10  # Below this, trigger search broadening
MAX_SEARCH_RETRIES = 2       # Assessment requirement: at most 2 retries
BATCH_SIZE = 50              # Keeps each LLM analysis call well within context limits
HIGH_CONFIDENCE_MIN = 20     # >= 20 postings -> High confidence
MEDIUM_CONFIDENCE_MIN = 8    # 8-19 postings -> Medium confidence; < 8 -> Low
