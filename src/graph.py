"""Builds the StateGraph. Routing decisions are plain functions over state,
so they are deterministic, unit-testable, and made by the graph, not the LLM."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src import config, nodes
from src.state import AgentState

MIN_POSTINGS = 30   # "enough" = the same bar as a High-confidence insight
MAX_RETRIES = 2


def route_after_clarity(state) -> str:
    """Decision 1: pause to ask, or skip straight to planning."""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_fetch(state) -> str:
    """Decision 2: enough postings, or broaden and refetch (max 2 retries,
    and never past the per-run API-call cap)."""
    enough = len(state.get("postings", [])) >= MIN_POSTINGS
    out_of_retries = state.get("retries", 0) >= MAX_RETRIES
    out_of_budget = state.get("api_calls", 0) >= config.MAX_API_CALLS
    return "analyse" if (enough or out_of_retries or out_of_budget) else "broaden"


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name in ["intake", "check_clarity", "clarify", "plan_search",
                 "fetch_postings", "broaden", "analyse", "write_brief"]:
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "check_clarity")  # re-check: allows asking once more
    g.add_edge("plan_search", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch,
                            {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)
    # MemorySaver stores a checkpoint after each step, keyed by thread_id,
    # which is what lets a paused run resume exactly where it stopped.
    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    from langgraph.types import Command
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "demo-1"}}
    req = {"role": "Engineer", "location": "Texas",
           "seniority": None, "remote": None, "currency": None}
    graph.invoke({"request": req}, cfg)
    snap = graph.get_state(cfg)
    print("Paused at:", snap.next)
    print("Questions:", snap.tasks[0].interrupts[0].value["questions"])
    final = graph.invoke(Command(resume="software"), cfg)
    print("Role after resume:", final["request"]["role"])
    print("Postings:", len(final["postings"]), "Retries:", final["retries"])
    print("Brief:", final["brief"]["summary"])
    print("Run notes:", final["run_notes"])