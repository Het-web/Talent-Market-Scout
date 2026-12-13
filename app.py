"""Minimal web UI for the Talent Market Scout Agent. Run: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from src import config
from src.graph import build_graph
from src.report import render_markdown

st.set_page_config(page_title="Talent Market Scout", layout="wide")

NODE_LABELS = {
    "intake": "Reading the request",
    "check_clarity": "Checking whether the request is clear",
    "clarify": "Recording your answer",
    "plan_search": "Planning the search",
    "fetch_postings": "Fetching postings from Adzuna",
    "extract_postings": "Labelling postings (relevance, skills, pay period)",
    "broaden": "Too few relevant postings: broadening the search",
    "analyse": "Computing demand, pay and skills in Python",
    "write_brief": "Writing the brief",
}


@st.cache_resource
def get_graph():
    # Streamlit re-runs this script on every click. Caching keeps ONE graph and ONE
    # MemorySaver per server process, so a paused run survives the reruns.
    return build_graph()


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)   # one LangGraph thread per run, per browser tab
ss.setdefault("brief", None)
ss.setdefault("steps", [])


def cfg():
    return {"configurable": {"thread_id": ss.thread_id}}


def run(payload):
    """Stream the graph until it pauses at interrupt() or finishes."""
    with st.status("Working...", expanded=True) as status:
        for update in graph.stream(payload, cfg(), stream_mode="updates"):
            for node in update:
                if node == "__interrupt__":
                    continue
                label = NODE_LABELS.get(node, node)
                ss.steps.append(label)
                status.write(label)
        snap = graph.get_state(cfg())
        if snap.next:                                   # paused
            status.update(label="Waiting for your answer", state="complete")
        else:
            ss.brief = snap.values.get("brief")
            status.update(label="Brief ready", state="complete")


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Talent Market Scout")
    st.caption("Data: [The Adzuna API](https://www.adzuna.co.uk)")
    missing = config.missing_keys()
    if missing:
        st.error(f"Missing keys in .env: {', '.join(missing)}")
    st.write(f"API-call cap: {config.MAX_API_CALLS} ({config.APP_ENV})")
    st.write("Models: " + " → ".join(config.LLM_CHAIN))
    if ss.steps:
        with st.expander("Steps this run", expanded=False):
            for s in ss.steps:
                st.write("• " + s)

st.title("Talent market brief")

# ---------- 1. New request ----------
with st.form("request"):
    c1, c2 = st.columns(2)
    role = c1.text_input("Role", placeholder="e.g. Data Analyst")
    location = c2.text_input("Location", placeholder="e.g. Bangalore")
    c3, c4, c5 = st.columns(3)
    seniority = c3.text_input("Seniority (optional)")
    remote = c4.selectbox("Work mode (optional)", ["", "remote", "onsite", "hybrid"])
    currency = c5.text_input("Currency (optional)", placeholder="e.g. INR")
    start = st.form_submit_button("Run agent", disabled=bool(missing))

if start:
    if not role.strip() or not location.strip():
        st.warning("Please enter a role and a location.")
    else:
        ss.thread_id, ss.brief, ss.steps = str(uuid.uuid4()), None, []
        req = {"role": role.strip(), "location": location.strip(),
               "seniority": seniority.strip() or None, "remote": remote or None,
               "currency": currency.strip().upper() or None}
        run({"request": req})
        st.rerun()

# ---------- 2. Clarifying pause ----------
if ss.thread_id:
    snap = graph.get_state(cfg())
    if snap.next:
        questions = snap.tasks[0].interrupts[0].value["questions"]
        st.info("The agent needs more detail before searching:")
        for i, q in enumerate(questions, 1):
            st.markdown(f"**{i}.** {q}")
        with st.form("answer"):
            answer = st.text_input("Your answer", placeholder="e.g. software, whole state")
            send = st.form_submit_button("Continue")
        if send:
            run(Command(resume=answer))   # same thread_id -> resumes the paused run
            st.rerun()

# ---------- 3. Brief ----------
if ss.brief:
    b = ss.brief
    o = b["hiring_outlook"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Hiring outlook", o["rating"])
    c2.metric("Postings analysed", b["run_notes"]["postings_analysed"])
    band = b["recommendations"]["salary_band"]
    c3.metric("Median disclosed pay",
              f"{band['currency']} {band['median']:,}" if band else "Not disclosed")
    md = render_markdown(b)
    t1, t2, t3 = st.tabs(["Brief", "Run notes", "JSON"])
    with t1:
        st.markdown(md)
    with t2:
        for line in b["run_notes"]["log"]:
            st.write("• " + line)
    with t3:
        st.json(b)
    d1, d2 = st.columns(2)
    d1.download_button("Download brief.md", md, "brief.md", "text/markdown")
    d2.download_button("Download brief.json", json.dumps(b, ensure_ascii=False, indent=2),
                       "brief.json", "application/json")