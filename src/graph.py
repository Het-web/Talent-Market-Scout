"""Builds the StateGraph. Routing decisions are plain functions over state,
so they are deterministic, unit-testable, and made by the graph, not the LLM."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src import config, nodes, tools
from src.analysis import relevant_count
from src.state import AgentState

MIN_POSTINGS = 30   # "enough" = the same bar as a High-confidence insight
MAX_RETRIES = 2


def route_after_clarity(state) -> str:
    """Decision 1: pause to ask, or skip straight to planning."""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_fetch(state) -> str:
    """Decision 2: enough postings, or broaden and refetch (max 2 retries,
    and never past the per-run API-call cap). Runs after extract_postings."""
    # PDF: broaden when too few RELEVANT postings (relevance flag added in Step 7).
    enough = relevant_count(state.get("postings", [])) >= MIN_POSTINGS
    out_of_retries = state.get("retries", 0) >= MAX_RETRIES
    # Same strict rule as fetch_postings: not even one more worst-case page fits.
    out_of_budget = config.MAX_API_CALLS - state.get("api_calls", 0) < tools.MAX_ATTEMPTS
    return "analyse" if (enough or out_of_retries or out_of_budget) else "broaden"


def route_after_plan(state) -> str:
    """Optional second pause: confirm the plan before spending any API calls."""
    if state.get("require_plan_approval") and not state.get("plan_approved"):
        return "confirm_plan"
    return "fetch_postings"


def route_after_confirm(state) -> str:
    """Approved -> fetch; change requested -> re-plan (and confirm again)."""
    return "fetch_postings" if state.get("plan_approved") else "plan_search"


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name in ["intake", "check_clarity", "clarify", "plan_search",
                 "confirm_plan", "fetch_postings", "extract_postings", "broaden", "analyse", "write_brief"]:
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "check_clarity")  # re-check: allows asking once more
    g.add_conditional_edges("plan_search", route_after_plan,
                            {"confirm_plan": "confirm_plan", "fetch_postings": "fetch_postings"})
    g.add_conditional_edges("confirm_plan", route_after_confirm,
                            {"fetch_postings": "fetch_postings", "plan_search": "plan_search"})
    g.add_edge("fetch_postings", "extract_postings")
    # Decision 2 runs AFTER labelling, so it counts relevant postings only.
    g.add_conditional_edges("extract_postings", route_after_fetch,
                            {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)
    # MemorySaver stores a checkpoint after each step, keyed by thread_id,
    # which is what lets a paused run resume exactly where it stopped.
    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    # Interactive dev run: python -m src.graph "Engineer" "Texas"
    import sys
    import uuid

    from langgraph.types import Command

    role = sys.argv[1] if len(sys.argv) > 1 else "Engineer"
    location = sys.argv[2] if len(sys.argv) > 2 else "Texas"
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    req = {"role": role, "location": location, "seniority": None,
           "remote": None, "currency": None}
    result = graph.invoke({"request": req}, cfg)
    while graph.get_state(cfg).next:  # non-empty = paused at interrupt()
        qs = graph.get_state(cfg).tasks[0].interrupts[0].value["questions"]
        print("\nAgent asks:")
        for q in qs:
            print(" -", q)
        result = graph.invoke(Command(resume=input("Your answer: ")), cfg)
    print("\nRefined request:", result["request"])
    print("Plan:", result["plan"])
    print("Questions:", result["questions"])
    print("Answers:", result["answers"])
    print("Postings:", len(result["postings"]), "| API calls:", result["api_calls"],
          "| Retries:", result["retries"])
    a = result["analysis"]
    print("Basis:", a["basis"], "| Coverage:", a["coverage"])
    print("Pay:", {k: a["pay"][k] for k in ("currency", "disclosed", "predicted", "none",
                                            "disclosed_share", "periods", "annual")})
    print("Top skills:", a["skills"]["top"][:8])
    print("Demand:", {k: a["demand"][k] for k in ("analysed", "distinct_employers",
                                                  "top5_share", "recency", "market_volume")})
    print("Top employers:", a["demand"]["top_employers"][:5])
    print("Run notes:")
    for n in result["run_notes"]:
        print("  -", n)
    print("Brief:", result["brief"]["summary"])