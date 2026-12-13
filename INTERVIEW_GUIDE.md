# Interview Preparation & Code Walkthrough Guide

This guide explains **every file, key line, and design decision** in the Talent Market Scout Agent so you can confidently answer any technical question during your Joveo live walkthrough and interview.

---

## 1. High-Level Architecture (30-Second Pitch)
> "I built the Talent Market Scout Agent as an explicit **LangGraph `StateGraph`** backed by a typed `ScoutState` (`TypedDict`) and Pydantic v2 output schemas. It has two conditional routing decisions—**clarify vs. skip** (implemented with `interrupt()` and `Command(resume=...)` on a `MemorySaver` checkpointer) and **broaden vs. analyse** (capped at 2 retries). For fetching, Gemini uses LangChain `@tool` calling against the **Adzuna Jobs API** (with public no-key fallbacks). For large result sets, it fans out into **parallel batches of 50** using LangGraph's `Send` API, computes exact salary statistics deterministically in Python, and produces a structured `MarketBrief` in both JSON and Markdown."

---

## 2. File-by-File & Line-by-Line Walkthrough

### A. `src/config.py` — LLM Factory & Thresholds
- **`get_llm(temperature=0.0)`**: Reads `LLM_PROVIDER` and `LLM_MODEL` from `.env` and returns a LangChain chat model (`ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite` by default, or OpenAI/Anthropic). Centralizing this means swapping models requires zero changes to node code.
- **Thresholds**:
  - `MIN_POSTINGS_THRESHOLD = 10`: Below 10 unique postings, we trigger search broadening.
  - `MAX_SEARCH_RETRIES = 2`: Enforces the assessment rule ("at most twice").
  - `BATCH_SIZE = 50`: Keeps each LLM analysis call well under context limits even for 200+ postings.
  - `HIGH_CONFIDENCE_MIN = 20`, `MEDIUM_CONFIDENCE_MIN = 8`: Explicit, defensible thresholds for confidence tags (`High >= 20`, `Medium 8–19`, `Low < 8`).

### B. `src/schemas.py` — Pydantic v2 Models
Why Pydantic here? Because `llm.with_structured_output(Model)` converts the Pydantic class and every `Field(description=...)` into a strict JSON schema for the LLM. We never parse free text with regex.
- **`HiringRequest`**: Normalized intake (`role`, `location`, `seniority`, `work_mode`, `currency`).
- **`ClarityAssessment`**: `is_clear: bool`, `reason: str`, `questions: list[str]` (max 3).
- **`SearchPlan`**: `title_variants` (1–5), `location`, `country_code`, `max_days_old`, `target_postings`.
- **`JobPosting`**: Normalized posting record with `id` (for deduplication) and `salary_min_annual` / `salary_max_annual` (normalized to annual).
- **`BatchAnalysis`**: Per-batch output (`top_employers`, `recency_summary`, `skills: list[SkillCount]`).
- **`MarketBrief`**: Final brief (`summary`, `insights`, `recommendations`, `hiring_outlook`, `run_notes`).

### C. `src/state.py` — `ScoutState` (`TypedDict`)
Why `TypedDict` instead of Pydantic for graph state? LangGraph natively merges partial dict updates returned by nodes (`return {"postings": deduped}`).
- **`messages: Annotated[list[Any], add_messages]`**: Uses LangGraph's `add_messages` reducer so tool-calling messages append rather than overwrite.
- **`api_errors: Annotated[list[str], operator.add]`**: Reducer that appends non-fatal API warnings across nodes.
- **`batch_analyses: Annotated[list[BatchAnalysis], operator.add]`**: Critical for parallel `Send` branches—each parallel `analyse_batch` node returns `[analysis]`, and `operator.add` concatenates all parallel results into one list.
- **`compensation_stats: dict[str, Any]`**: Holds exact Python-computed salary math (`median`, `p25`, `p75`, `disclosure_rate_pct`).

### D. `src/tools/jobs_api.py` & `src/tools/normalizer.py`
- **`@tool def search_jobs(...)`**: Exposes the Jobs API to the LLM. When bound with `llm.bind_tools([search_jobs])`, the LLM reads the docstring and type hints to decide what `query`, `location`, `country_code`, and `page` to pass.
- **Primary + Fallback**: Queries **Adzuna** first when `ADZUNA_APP_ID`/`ADZUNA_APP_KEY` are set; falls back to **The Muse**, **Remotive**, and **Arbeitnow** (no-key JSON APIs). Handles `429` rate limits and timeouts (`REQUEST_TIMEOUT = 15`) gracefully.
- **`parse_salary_string` & `compute_compensation_stats`**: Converts hourly (`* 2080`), monthly (`* 12`), weekly (`* 52`), and `k`/`LPA` values to annual in one currency, deduplicates by `id` and `(title, company, location)`, and computes exact median and P25–P75 in Python (`statistics`).

### E. `src/nodes/intake.py` — Step 1 & Step 2 (HITL)
- **`intake_node`**: Runs two structured LLM calls (`HiringRequest` and `ClarityAssessment`) and initializes `retry_count = 0`.
- **`clarify_node`**:
  - Calls `user_response = interrupt({...})`. This **checkpoints** the entire graph state to `MemorySaver` and pauses execution, returning `__interrupt__` to the caller (`main.py` or `app.py`).
  - When the caller invokes `graph.invoke(Command(resume=answers), config=config)` on the **same `thread_id`**, LangGraph resumes right inside `clarify_node`, `interrupt()` returns `answers`, and we re-parse `HiringRequest` with the new details.

### F. `src/nodes/search.py` — Step 3
- **`plan_search_node`**: Drafts `SearchPlan`.
- **`fetch_postings_node`**: Calls `llm.bind_tools([search_jobs])`, executes each tool call (capped at 5 per step, with a safety fallback if the LLM emits 0 tool calls), and deduplicates results.
- **`broaden_search_node`**: Increments `retry_count` and widens `title_variants`, `location`, and `max_days_old`.

### G. `src/nodes/analysis.py` & `src/nodes/brief.py` — Step 4 & Step 5
- **`analyse_batch_node`**: Receives a batch of up to 50 postings via `Send`, extracts top employers, recency, and canonicalized skills (counted once per posting).
- **`merge_analysis_node`**: Computes exact `compensation_stats` in Python.
- **`write_brief_node`**: Merges skill/employer counts deterministically with `Counter`, calls `llm.with_structured_output(MarketBrief)` (with a 2-attempt retry loop), enforces exact audit counts in `RunNotes`, and renders Markdown (`render_markdown_brief`).

### H. `src/graph.py` — Wiring & Conditional Edges
- **`route_after_intake`**: Returns `"clarify"` if `not state["is_clear"]`, else `"plan_search"`.
- **`route_after_fetch`**: Returns `"broaden_search"` if `len(postings) < 10 and retry_count < 2`; otherwise returns a list of `Send("analyse_batch", ...)` objects—one per 50-posting chunk.
- **`builder.compile(checkpointer=MemorySaver())`**: Required so `interrupt()` can save and resume state by `thread_id`.

---

## 3. Common Live Interview Questions & Answers

1. **Q: Why did you compute salary stats in Python instead of letting the LLM do it?**
   - *Answer:* LLMs are unreliable at arithmetic over 50+ numbers and prone to hallucinating medians or quartiles. Computing `median`, `p25`, `p75`, and `disclosure_rate_pct` deterministically in `normalizer.py` guarantees every number in the brief traces back to real postings.
2. **Q: What happens if the user's `thread_id` is different on `Command(resume=...)`?**
   - *Answer:* It would start a brand-new thread instead of resuming the paused checkpoint. That's why both `main.py` and `app.py` store and reuse the exact same `thread_id` in `config = {"configurable": {"thread_id": thread_id}}`.
3. **Q: How does your agent handle > 200 postings without hitting context limits?**
   - *Answer:* `route_after_fetch` splits `postings` into chunks of `BATCH_SIZE = 50` and fans them out in parallel using LangGraph's `Send` API. Each `analyse_batch` node summarizes its 50 postings into a compact `BatchAnalysis`, and `operator.add` merges them before `write_brief`.
4. **Q: What happens if the Jobs API fails or returns 0 postings after 2 retries?**
   - *Answer:* Network/HTTP/429 errors are caught in `jobs_api.py` and appended to `api_errors`. After 2 retries (`retry_count == 2`), `route_after_fetch` stops retrying and routes to `analyse_batch` with whatever postings exist (even 0), and `write_brief` explicitly notes the thin data and `Low` confidence in `RunNotes`.
