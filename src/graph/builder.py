"""LangGraph StateGraph assembly with MemorySaver checkpointer."""

from __future__ import annotations

from functools import partial
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.graph.routing import (
    route_after_collection,
    route_after_plan_approval,
    route_after_understand,
)
from src.graph.state import AgentState
from src.nodes.branches import analyse_demand, analyse_salary, analyse_skills
from src.nodes.collection import broaden_search, collect_jobs
from src.nodes.planning import approve_search_plan, create_search_plan
from src.nodes.request import clarify_request, understand_request
from src.nodes.synthesis import generate_report, synthesise_market


def build_graph(
    llm: BaseChatModel | None = None,
    checkpointer: MemorySaver | None = None,
    use_llm_branches: bool | None = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("understand_request", partial(understand_request, llm=llm))
    builder.add_node("clarify_request", partial(clarify_request, llm=llm))
    builder.add_node("create_search_plan", partial(create_search_plan, llm=llm))
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("collect_jobs", partial(collect_jobs, llm=llm))
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_demand", analyse_demand)
    builder.add_node("analyse_salary", partial(analyse_salary, llm=llm, use_llm=use_llm_branches))
    builder.add_node("analyse_skills", partial(analyse_skills, llm=llm, use_llm=use_llm_branches))
    builder.add_node(
        "synthesise_market",
        partial(synthesise_market, llm=llm, use_llm=(True if use_llm_branches is None else use_llm_branches)),
    )
    builder.add_node("generate_report", generate_report)

    builder.add_edge(START, "understand_request")
    builder.add_conditional_edges(
        "understand_request",
        route_after_understand,
        {"clarify_request": "clarify_request", "create_search_plan": "create_search_plan"},
    )
    builder.add_edge("clarify_request", "create_search_plan")
    builder.add_edge("create_search_plan", "approve_search_plan")
    builder.add_conditional_edges(
        "approve_search_plan",
        route_after_plan_approval,
        {
            "collect_jobs": "collect_jobs",
            "approve_search_plan": "approve_search_plan",
            "generate_report": "generate_report",
        },
    )
    builder.add_conditional_edges(
        "collect_jobs",
        route_after_collection,
        ["broaden_search", "analyse_demand", "analyse_salary", "analyse_skills"],
    )
    builder.add_edge("broaden_search", "collect_jobs")

    builder.add_edge("analyse_demand", "synthesise_market")
    builder.add_edge("analyse_salary", "synthesise_market")
    builder.add_edge("analyse_skills", "synthesise_market")
    builder.add_edge("synthesise_market", "generate_report")
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
