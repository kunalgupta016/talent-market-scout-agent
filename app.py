"""Minimal Streamlit Web UI for the Talent Market Scout Agent (handles HITL pause)."""

import json
import uuid

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph

st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🧭", layout="centered")
st.title("Talent Market Scout Agent")
st.caption("Human-in-the-loop LangGraph agent for evidence-backed talent market briefs.")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "interrupt_payload" not in st.session_state:
    st.session_state.interrupt_payload = None
if "final_result" not in st.session_state:
    st.session_state.final_result = None


def _run_graph(input_or_cmd):
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    result = st.session_state.graph.invoke(input_or_cmd, config=config)
    if "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        st.session_state.interrupt_payload = intr.value if hasattr(intr, "value") else intr
        st.session_state.final_result = None
    else:
        st.session_state.interrupt_payload = None
        st.session_state.final_result = result


with st.form("request_form"):
    raw_req = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore  OR  Engineer, Texas",
    )
    submitted = st.form_submit_button("Scout Market")

if submitted and raw_req.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    with st.spinner("Evaluating request and scouting market..."):
        _run_graph({"raw_request": raw_req.strip()})

# Step 2 HITL Pause UI
if st.session_state.interrupt_payload:
    payload = st.session_state.interrupt_payload
    st.warning(f"**Clarification Needed:** {payload.get('reason', '')}")
    questions = payload.get("questions", [])
    with st.form("clarify_form"):
        answers = []
        for idx, q in enumerate(questions):
            ans = st.text_input(f"Q{idx + 1}: {q}", key=f"q_{idx}")
            answers.append(ans)
        resumed = st.form_submit_button("Submit Answers & Resume")

    if resumed:
        cleaned = [a.strip() or "No preference" for a in answers]
        with st.spinner("Resuming agent from checkpoint..."):
            _run_graph(Command(resume=cleaned))
        st.rerun()

# Step 5 Final Output UI
if st.session_state.final_result:
    res = st.session_state.final_result
    md = res.get("markdown_brief", "")
    brief = res.get("market_brief")

    tab_md, tab_json = st.tabs(["Markdown Brief", "Structured JSON"])
    with tab_md:
        st.markdown(md)
    with tab_json:
        if brief is not None:
            st.json(json.loads(json.dumps(brief.model_dump())))
