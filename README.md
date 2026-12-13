# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire.

---

## Architecture Overview

```
START
  │
  ▼
intake (parse HiringRequest + assess clarity)
  │
  ├── [ambiguous] ──▶ clarify (interrupt() -> Command(resume=answers)) ──┐
  │                                                                      ▼
  └── [clear] ────────────────────────────────────────────────────▶ plan_search
                                                                         │
                                                                         ▼
                                                                   fetch_postings (@tool search_jobs + dedupe)
                                                                         │
                                    ┌── [too few & retries < 2] ──▶ broaden_search
                                    │                                    │
                                    └────────────────────────────────────┘
                                    │
                                    ▼ [enough postings OR retries == 2]
                          Send("analyse_batch")  (parallel batches of 50)
                                    │
                                    ▼
                             merge_analysis (deterministic Python salary stats)
                                    │
                                    ▼
                              write_brief (Pydantic MarketBrief -> JSON + Markdown)
                                    │
                                    ▼
                                   END
```

---

## Setup & Installation

1. **Clone the repository and create a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your LLM API key:
   ```bash
   cp .env.example .env
   ```
   - **LLM:** Set `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY=...` (or `openai` / `anthropic`).
   - **Jobs API:** If `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` are set, Adzuna is queried first. If omitted, the agent automatically uses free, no-key public JSON APIs (**The Muse**, **Remotive**, and **Arbeitnow**).

---

## How to Run

### 1. Interactive CLI
```bash
# Clear request (skips pause)
python main.py "Data Analyst, Bangalore"

# Ambiguous request (triggers Step 2 HITL pause)
python main.py "Engineer, Texas"
```

### 2. Minimal Web UI (Streamlit)
```bash
streamlit run app.py
```

### 3. Run Tests
```bash
python -m pytest -v
```

---

## Sample Outputs
See the `samples/` directory for two complete runs (each containing `brief.json`, `brief.md`, and `qa.json`):
- `samples/clear_data_analyst_bangalore/` — Direct run with no clarifying pause.
- `samples/ambiguous_engineer_texas/` — Triggered Step 2 `interrupt()`, collected user answers, and resumed on the same thread.

---

## Known Limitations
1. **Salary disclosure on public no-key APIs:** Without Adzuna credentials, public boards like The Muse and Arbeitnow rarely include structured salary fields, so compensation confidence is often tagged `Low` unless postings disclose pay in text.
2. **In-memory checkpointer:** `MemorySaver` stores paused thread state in RAM; restarting the process clears active threads (swappable for `SqliteSaver` or `PostgresSaver` in production).
3. **Approximate FX conversion:** Cross-currency normalization uses static reference rates in `src/tools/normalizer.py`.
