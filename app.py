"""Web UI for the Talent Market Scout Agent. Run: streamlit run app.py
Display only: every number shown is read from the brief/analysis the graph computed."""
import html
import hmac
import json
import os
import uuid

import streamlit as st
from langgraph.types import Command

# On Streamlit Cloud, keys live in st.secrets, not .env. Copy them into environment
# variables BEFORE src.config is imported. Locally there are no secrets, so .env is used.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(_k, str(_v))
except Exception:
    pass

from src import config
from src.graph import build_graph
from src.report import render_markdown

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

# Password gate (only if APP_PASSWORD is set). Locally there is no password, so gate is skipped.
_pw = os.getenv("APP_PASSWORD")
if _pw and not st.session_state.get("authed"):
    st.markdown("### 🔒 Talent Market Scout")
    entered = st.text_input("Access password", type="password")
    if entered and hmac.compare_digest(entered, _pw):
        st.session_state.authed = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    st.stop()

PIPELINE = [("check_clarity", "Understand"), ("clarify", "Clarify"), ("plan_search", "Plan"),
            ("confirm_plan", "Confirm"), ("fetch_postings", "Fetch"), ("extract_postings", "Label"),
            ("analyse", "Analyse"), ("write_brief", "Brief")]
NODE_LABELS = {
    "intake": "Reading the request",
    "check_clarity": "Checking whether the request is clear",
    "clarify": "Recording your answer",
    "plan_search": "Planning the search",
    "confirm_plan": "Recording your confirmation",
    "fetch_postings": "Fetching postings from the Adzuna API",
    "extract_postings": "Labelling postings (relevance, skills, pay period)",
    "broaden": "Too few relevant postings: broadening the search",
    "analyse": "Computing demand, pay and skills in Python",
    "write_brief": "Writing the brief",
}
OUTLOOK = {"Favourable": ("#15803d", "#dcfce7", "🟢"),
           "Competitive": ("#b45309", "#fef3c7", "🟠"),
           "Hard to fill": ("#b91c1c", "#fee2e2", "🔴")}
CONF = {"High": ("#166534", "#dcfce7"), "Medium": ("#92400e", "#fef3c7"),
        "Low": ("#991b1b", "#fee2e2")}

st.markdown("""<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 60%,#db2777 100%);
  color:#fff; padding:1.4rem 1.8rem; border-radius:18px; margin-bottom:1rem;}
.hero h1 {color:#fff; margin:0; font-size:2rem;}
.hero p {margin:.3rem 0 0; opacity:.92;}
.card {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:1rem 1.2rem;
  margin-bottom:.8rem; box-shadow:0 1px 3px rgba(15,23,42,.06); color:#0f172a;}
.kpi {text-align:center;}
.kpi .v {font-size:1.7rem; font-weight:700; color:#4f46e5;}
.kpi .l {font-size:.85rem; color:#64748b;}
.badge {display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.75rem;
  font-weight:700; margin-right:.4rem;}
.muted {color:#64748b; font-size:.85rem;}
.stepper {display:flex; gap:.4rem; flex-wrap:wrap; margin:.4rem 0 1rem;}
.step {flex:1; min-width:95px; text-align:center; padding:.45rem .3rem; border-radius:10px;
  background:#e2e8f0; color:#475569; font-size:.82rem; font-weight:600;}
.step.done {background:#4f46e5; color:#fff;}
.step.wait {background:#f59e0b; color:#fff;}
.step.skip {background:#f1f5f9; color:#94a3b8; text-decoration:line-through;}
.ask {background:#fffbeb; border:2px solid #f59e0b; border-radius:14px; padding:1rem 1.2rem;
  color:#0f172a; margin-bottom:.8rem;}
.outlook {border-radius:16px; padding:1.1rem 1.4rem; margin-bottom:1rem;}
.outlook .r {font-size:1.6rem; font-weight:800;}
.track {position:relative; height:16px; background:#e2e8f0; border-radius:8px; margin:1.6rem 0 .4rem;}
.mid50 {position:absolute; top:0; height:16px; background:#a5b4fc; border-radius:8px;}
.med {position:absolute; top:-6px; width:4px; height:28px; background:#4f46e5; border-radius:2px;}
.barrow {display:flex; align-items:center; gap:.6rem; margin:.3rem 0; font-size:.88rem;}
.barrow .name {width:38%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
.barrow .bar {flex:1; background:#eef2ff; border-radius:6px; height:12px;}
.barrow .fill {height:12px; border-radius:6px;}
.barrow .val {width:3.5rem; text-align:right; color:#475569;}
.chip {display:inline-block; background:#eef2ff; color:#3730a3; border-radius:999px;
  padding:.2rem .7rem; margin:.15rem; font-size:.82rem; font-weight:600;}
</style>""", unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def card(body, cls="card"):
    st.markdown(f'<div class="{cls}">{body}</div>', unsafe_allow_html=True)


@st.cache_resource
def get_graph():
    # Streamlit re-runs this script on every click. Caching keeps ONE graph and ONE
    # MemorySaver per server process, so a paused run survives the reruns.
    return build_graph()


graph = get_graph()
ss = st.session_state
for k, v in {"thread_id": None, "brief": None, "analysis": None,
             "done": [], "paused": False}.items():
    ss.setdefault(k, v)
for k, v in {"chat": [], "chat_tid": None, "chat_done": [], "chat_wait": None,
             "chat_brief": None, "chat_analysis": None}.items():
    ss.setdefault(k, v)


def cfg():
    return {"configurable": {"thread_id": ss.thread_id}}


def run(payload, tid, done):
    """Stream the graph until it pauses at interrupt() or finishes. Returns the snapshot."""
    cfg_ = {"configurable": {"thread_id": tid}}
    with st.status("Agent working...", expanded=True) as status:
        for update in graph.stream(payload, cfg_, stream_mode="updates"):
            for node in update:
                if node == "__interrupt__":
                    continue
                done.append(node)
                status.write("✓ " + NODE_LABELS.get(node, node))
        snap = graph.get_state(cfg_)
        status.update(label="Waiting for you" if snap.next else "Brief ready", state="complete")
    return snap


def stepper(done, wait, finished):
    """done: set of nodes that ran; wait: None, "questions" or "confirm";
       finished: True if brief is ready."""
    items = []
    for node, label in PIPELINE:
        cls = "done" if node in done else ""
        if node == "clarify" and wait == "questions":
            cls, label = "wait", "Waiting for you"
        elif node == "confirm_plan" and wait == "confirm":
            cls, label = "wait", "Your confirmation"
        elif node in ("clarify", "confirm_plan") and finished and node not in done:
            cls, label = "skip", f"{label} (not needed)"
        items.append(f'<div class="step {cls}">{esc(label)}</div>')
    st.markdown('<div class="stepper">' + "".join(items) + "</div>", unsafe_allow_html=True)


def bars(rows, color):
    """rows: (label, share 0-1, value text). Shares come from the analysis."""
    out = []
    for label, share, text in rows:
        pct = max(2, min(100, round(share * 100)))
        out.append(f'<div class="barrow"><div class="name" title="{esc(label)}">{esc(label)}</div>'
                   f'<div class="bar"><div class="fill" style="width:{pct}%;background:{color}">'
                   f'</div></div><div class="val">{esc(text)}</div></div>')
    return "".join(out)


def salary_bar(band, annual):
    lo, hi = annual["min"], annual["max"]
    span = max(hi - lo, 1)
    pos = lambda x: round((x - lo) / span * 100, 1)
    cur = band["currency"]
    return (f'<div class="track"><div class="mid50" style="left:{pos(band["p25"])}%;'
            f'width:{max(pos(band["p75"]) - pos(band["p25"]), 1)}%"></div>'
            f'<div class="med" style="left:calc({pos(band["median"])}% - 2px)"></div></div>'
            f'<div class="muted" style="display:flex;justify-content:space-between">'
            f'<span>min {cur} {lo:,}</span><span>max {cur} {hi:,}</span></div>'
            f'<div style="margin-top:.5rem"><b>Median {cur} {band["median"]:,}</b> · middle 50% '
            f'{cur} {band["p25"]:,} to {band["p75"]:,} · {band["postings"]} disclosed salaries</div>')


def show_brief(b, a):
    """Display the brief and analysis. b = brief dict, a = analysis dict."""
    d, pay = a.get("demand", {}), a.get("pay", {})
    o = b["hiring_outlook"]
    fg, bg, icon = OUTLOOK[o["rating"]]
    st.markdown(f'<div class="outlook" style="background:{bg};border:2px solid {fg}">'
                f'<div class="muted" style="color:{fg}">HIRING OUTLOOK</div>'
                f'<div class="r" style="color:{fg}">{icon} {esc(o["rating"])}</div>'
                f'<div style="color:#0f172a">{esc(o["reason"])}</div></div>',
                unsafe_allow_html=True)

    vol = (d.get("market_volume") or {}).get("total_available")
    kpis = [("Postings analysed", f'{b["run_notes"]["postings_analysed"]:,}'),
            ("Listed on Adzuna", f"{vol:,}" if vol is not None else "n/a"),
            ("Distinct employers", f'{d.get("distinct_employers", 0):,}'),
            ("Disclose pay", f'{round(pay.get("disclosed_share", 0) * 100)}%')]
    for col, (label, value) in zip(st.columns(4), kpis):
        with col:
            card(f'<div class="kpi"><div class="v">{esc(value)}</div>'
                 f'<div class="l">{esc(label)}</div></div>')

    for c in b["caveats"]:
        st.warning(c, icon="⚠️")
    card(f"<b>Summary</b><p style='margin:.4rem 0 0'>{esc(b['summary'])}</p>")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Insights")
        for it in b["insights"]:
            cf, cb = CONF[it["confidence"]]
            card(f'<span class="badge" style="color:{cf};background:{cb}">{it["confidence"]}</span>'
                 f'<span class="muted">{it["postings"]} postings</span>'
                 f'<div style="margin-top:.35rem">{esc(it["text"])}</div>')
        with st.expander("How confidence is set"):
            st.markdown("- **High:** 30+ postings and consistent evidence\n- **Medium:** 10-29 "
                        "postings, or mixed evidence\n- **Low:** under 10 postings (directional "
                        "only)\n\nMixed = adjacent roles included, pay middle-50% wider than half "
                        "the median, or the top skill in under 25% of postings.")
    with right:
        r = b["recommendations"]
        st.markdown("#### Recommendations")
        band, annual = r["salary_band"], pay.get("annual")
        pay_html = (salary_bar(band, annual) if band and annual
                    else f"<div class='muted'>{esc(r['salary_note'])}</div>")
        note = f"<div class='muted' style='margin-top:.4rem'>{esc(r['salary_note'])}</div>" if band else ""
        card(f"<div class='muted'>SUGGESTED JOB TITLE</div><div style='font-size:1.2rem;"
             f"font-weight:700'>{esc(r['job_title'])}</div>")
        card(f"<div class='muted'>SALARY BAND (ANNUAL)</div>{pay_html}{note}")
        chips = "".join(f'<span class="chip">{esc(s)}</span>' for s in r["top_skills"])
        card("<div class='muted'>LEAD THE JOB DESCRIPTION WITH</div>"
             + (chips or "<span class='muted'>Not enough skill data</span>"))

    sk, emp = a.get("skills", {}), d.get("top_employers", [])
    c1, c2 = st.columns(2)
    with c1:
        if sk.get("top"):
            rows = [(s["skill"], s["share"], f"{round(s['share'] * 100)}%") for s in sk["top"][:8]]
            card(f"<b>Most requested skills</b> <span class='muted'>(share of "
                 f"{sk['basis_postings']} LLM-read postings)</span>" + bars(rows, "#7c3aed"))
    with c2:
        n = d.get("analysed") or 0
        if emp and n:
            rows = [(e["company"], e["postings"] / n, str(e["postings"])) for e in emp[:8]]
            card("<b>Top hiring employers</b> <span class='muted'>(postings)</span>"
                 + bars(rows, "#db2777"))

    md = render_markdown(b)
    with st.expander("Run notes: questions, assumptions, every step"):
        rn = b["run_notes"]
        st.markdown(f"**Data source:** {rn['data_source']}  \n**Questions asked:** "
                    f"{' / '.join(rn['questions_asked']) or 'none (request was clear)'}  \n"
                    f"**Answers:** {' / '.join(rn['answers_given']) or '-'}  \n"
                    f"**Retries:** {rn['retries_used']} of 2 · **Adzuna calls:** {rn['api_calls']}"
                    f" · **LLM calls:** {rn['llm_models_used']}")
        for line in rn["log"]:
            st.markdown("- " + line)
    with st.expander("Raw JSON"):
        st.json(b)
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Download brief.md", md, "brief.md", "text/markdown",
                       use_container_width=True)
    d2.download_button("⬇ Download brief.json", json.dumps(b, ensure_ascii=False, indent=2),
                       "brief.json", "application/json", use_container_width=True)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🧭 Talent Market Scout")
    st.caption("Data: [The Adzuna API](https://www.adzuna.co.uk)")
    missing = config.missing_keys()
    if missing:
        st.error(f"Missing keys in .env: {', '.join(missing)}")
    st.markdown(f"**API-call cap:** {config.MAX_API_CALLS} ({config.APP_ENV})")
    cap = config.MAX_EXTRACT_BATCHES
    st.markdown(f"**LLM extraction:** {'full' if not cap else f'capped at {cap} batches'}")
    st.markdown("**Models:** " + " → ".join(f"`{m}`" for m in config.LLM_CHAIN))
    st.divider()
    st.markdown("**How it works**\n\n1. Asks if the request is unclear\n2. Searches real "
                "postings\n3. LLM labels them\n4. Python computes every number\n5. LLM writes "
                "the sentences, checked against the numbers")

# ---------- Header + mode switch ----------
st.markdown('<div class="hero"><h1>Talent market brief</h1><p>Turn a hiring request into an '
            'evidence-backed view of demand, pay and skills, built from real job postings.</p>'
            '</div>', unsafe_allow_html=True)

mode = st.radio("How do you want to start?", ["💬 Chat with the agent", "📝 Fill in a form"],
                horizontal=True)

# ---------- Form mode ----------
if not mode.startswith("💬"):
    with st.form("request"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Role", placeholder="e.g. Data Analyst")
        location = c2.text_input("Location", placeholder="e.g. Bangalore")
        with st.expander("Optional details"):
            c3, c4, c5 = st.columns(3)
            seniority = c3.text_input("Seniority", placeholder="e.g. senior")
            remote = c4.selectbox("Work mode", ["", "remote", "onsite", "hybrid"])
            currency = c5.text_input("Currency", placeholder="e.g. INR")
        start = st.form_submit_button("🔍 Run agent", type="primary", disabled=bool(missing))

    if start:
        if not role.strip() or not location.strip():
            st.warning("Please enter a role and a location.")
        else:
            ss.thread_id, ss.brief, ss.analysis, ss.done, ss.paused = str(uuid.uuid4()), None, None, [], False
            snap = run({"request": {"role": role.strip(), "location": location.strip(),
                                     "seniority": seniority.strip() or None, "remote": remote or None,
                                     "currency": currency.strip().upper() or None}},
                       ss.thread_id, ss.done)
            ss.paused = bool(snap.next)
            if not ss.paused:
                ss.brief = snap.values.get("brief")
                ss.analysis = snap.values.get("analysis")
            st.rerun()

    if ss.thread_id:
        stepper(set(ss.done), "questions" if ss.paused else None, bool(ss.brief))

    # ---------- Clarifying pause ----------
    if ss.thread_id and ss.paused:
        snap = graph.get_state(cfg())
        val = snap.tasks[0].interrupts[0].value
        if val.get("kind") == "confirm":
            p = val["plan"]
            r = val["request"]
            plan_msg = ("Here's the search I'll run:\n\n"
                        f"- **Role:** {r.get('role')}\n"
                        f"- **Location:** {p['location'] or 'whole country'} ({p['country'].upper()})\n"
                        f"- **Title variants:** {', '.join(p['titles'])}\n"
                        f"- **Postings from:** the last {p['date_range']} days\n"
                        f"- **Seniority:** {r.get('seniority') or 'any'} · **Work mode:** "
                        f"{r.get('remote') or 'any'} · **Currency:** {r.get('currency') or 'local'}\n\n"
                        "Reply **yes** to run it, or tell me what to change "
                        "(e.g. *senior only*, *last 14 days*).")
            card(plan_msg, "ask")
            with st.form("confirm"):
                answer = st.text_input("Your answer", placeholder="e.g. senior only, last 14 days")
                send = st.form_submit_button("Continue ➜", type="primary")
            if send:
                run(Command(resume=answer), ss.thread_id, ss.done)
                st.rerun()
        else:
            questions = val["questions"]
            rnd = snap.values.get("clarify_rounds", 0) + 1
            qs = "".join(f"<li>{esc(q)}</li>" for q in questions)
            card(f"<b>✋ The agent needs a bit more detail</b> <span class='muted'>(round {rnd} of 2)"
                 f"</span><ol style='margin:.5rem 0 0'>{qs}</ol>", "ask")
            with st.form("answer"):
                answer = st.text_input("Your answer", placeholder="e.g. software, whole state")
                send = st.form_submit_button("Continue ➜", type="primary")
            if send:
                run(Command(resume=answer), ss.thread_id, ss.done)
                st.rerun()

    # ---------- Brief ----------
    if ss.brief:
        show_brief(ss.brief, ss.analysis or {})

# ---------- Chat mode ----------
else:
    GREETING = ("Hi! Tell me who you're hiring and where, e.g. *\"I'm hiring data analysts "
                "in Delhi\"*. I'll ask about anything unclear, show you the search plan to "
                "confirm, then build the brief.")

    def say(role, text):
        ss.chat.append({"role": role, "content": text})

    def plan_message(val):
        p, r = val["plan"], val["request"]
        return ("Here's the search I'll run:\n\n"
                f"- **Role:** {r.get('role')}\n"
                f"- **Location:** {p['location'] or 'whole country'} ({p['country'].upper()})\n"
                f"- **Title variants:** {', '.join(p['titles'])}\n"
                f"- **Postings from:** the last {p['date_range']} days\n"
                f"- **Seniority:** {r.get('seniority') or 'any'} · **Work mode:** "
                f"{r.get('remote') or 'any'} · **Currency:** {r.get('currency') or 'local'}\n\n"
                "Reply **yes** to run it, or tell me what to change "
                "(e.g. *senior only*, *last 14 days*).")

    def chat_step(payload):
        snap = run(payload, ss.chat_tid, ss.chat_done)
        if snap.next:
            val = snap.tasks[0].interrupts[0].value
            ss.chat_wait = val.get("kind", "questions")
            if ss.chat_wait == "confirm":
                say("assistant", plan_message(val))
            else:
                qs = val["questions"]
                say("assistant", qs[0] if len(qs) == 1 else "A few quick questions:\n\n"
                    + "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1)))
        else:
            ss.chat_wait = None
            ss.chat_brief = snap.values.get("brief")
            ss.chat_analysis = snap.values.get("analysis")
            o = ss.chat_brief["hiring_outlook"]
            say("assistant", f"Done. Hiring outlook: **{o['rating']}**. {o['reason']} "
                             "The full brief is below.")

    if st.button("🔄 New chat"):
        ss.chat, ss.chat_tid, ss.chat_done = [], None, []
        ss.chat_wait, ss.chat_brief, ss.chat_analysis = None, None, None
        st.rerun()
    if ss.chat_tid:
        stepper(ss.chat_done, ss.chat_wait, bool(ss.chat_brief))
    with st.chat_message("assistant"):
        st.markdown(GREETING)
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if ss.chat_wait == "confirm" and st.button("✅ Confirm and run", type="primary"):
        say("user", "yes")
        chat_step(Command(resume="yes"))
        st.rerun()
    prompt = st.chat_input("Type your message", disabled=bool(missing))
    if prompt:
        say("user", prompt)
        if ss.chat_wait:                       # answering a question or the confirmation
            chat_step(Command(resume=prompt))  # same thread_id -> resumes the paused run
        else:                                  # a new request
            ss.chat_tid, ss.chat_done = str(uuid.uuid4()), []
            ss.chat_brief, ss.chat_analysis = None, None
            chat_step({"request": {"role": "", "location": "", "seniority": None,
                                   "remote": None, "currency": None, "message": prompt},
                       "require_plan_approval": True})
        st.rerun()
    if ss.chat_brief:
        show_brief(ss.chat_brief, ss.chat_analysis or {})