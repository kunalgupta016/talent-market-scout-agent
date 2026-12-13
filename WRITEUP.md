# Technical Write-Up: Talent Market Scout Agent

## 1. Architecture
The agent is built as an explicit **LangGraph `StateGraph`** backed by a typed `ScoutState` (`TypedDict` in `src/state.py`) and Pydantic v2 output schemas (`src/schemas.py`). I separated `ScoutState` from the Pydantic schemas intentionally: `TypedDict` lets each node return minimal partial updates and use LangGraph reducers (`add_messages` for tool-calling history and `operator.add` for parallel batch results and error logs), while Pydantic models enforce strict JSON schemas via `llm.with_structured_output(...)` at every LLM boundary.

Two explicit conditional edges govern control flow:
1. **`route_after_intake`**: Routes ambiguous requests (`is_clear == False`) to `clarify`, or skips straight to `plan_search`.
2. **`route_after_fetch`**: If deduplicated postings fall below `MIN_POSTINGS_THRESHOLD` (`10`) and `retry_count < 2`, routes to `broaden_search` (widening title variants, location, and date window). Once enough postings are gathered or 2 retries are exhausted, it fans out via LangGraph's **`Send` API** into parallel `analyse_batch` nodes (50 postings per batch), then converges at `merge_analysis` (where Python deterministically computes median, P25–P75, and pay disclosure rate) before `write_brief` generates the final `MarketBrief` in JSON and Markdown.

## 2. Human-in-the-Loop (HITL)
The Step 2 pause is implemented in `clarify_node` (`src/nodes/intake.py`) using LangGraph's `interrupt()` primitive paired with a `MemorySaver` checkpointer and a per-run `thread_id`. When `intake_node` flags an ambiguous request (e.g., `"Engineer, Texas"`), `clarify_node` emits 1–3 targeted questions inside `interrupt(...)`, which checkpoints the exact graph state and halts execution. Both the CLI (`main.py`) and Streamlit UI (`app.py`) inspect `__interrupt__`, collect the user's answers, and resume the same thread via `graph.invoke(Command(resume=answers), config=config)`. Execution continues from inside `clarify_node`, re-hydrating `HiringRequest` with the user's clarifications before entering `plan_search`.

## 3. Failure Modes (Honest Self-Assessment)
- **Thin salary data on no-key public APIs**: Without Adzuna keys, public JSON APIs (The Muse, Remotive, Arbeitnow) disclose salaries on a small fraction of listings, resulting in `Low` confidence compensation insights for some local markets.
- **Keyword-based filtering on broad feeds**: Public APIs without native geo-radius filters can return fewer results for specific cities (e.g., Bangalore), triggering the 2-retry broadening loop toward `"India"` or `"Remote"` and requiring honest caveats in `RunNotes`.
- **Skill variant edge cases**: Merging skill spellings (e.g., `"Postgres"` → `"PostgreSQL"`) relies on LLM normalization inside `analyse_batch_node`; occasional rare synonyms may still appear separately across batches.
- **Static FX rates**: Cross-currency salary normalization uses fixed reference rates rather than a live FX API.

## 4. What's Next
With more time, I would:
1. Swap `MemorySaver` for `SqliteSaver` or `PostgresSaver` so paused threads survive process restarts.
2. Add a LangGraph `Store` for long-term user preferences (default currency, preferred regions, and past search templates across runs).
3. Add a second optional `interrupt()` before `fetch_postings` so recruiters can approve or edit the generated `SearchPlan` before hitting external APIs.
4. Integrate live FX rates and an embedding-based skill canonicalizer so skill counts are 100% consistent across parallel batches.
