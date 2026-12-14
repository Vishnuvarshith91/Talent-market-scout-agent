"""Conditional routing functions for the LangGraph workflow."""

from __future__ import annotations

from src.config.settings import get_settings
from src.graph.state import AgentState


def route_after_understand(state: AgentState) -> str:
    """Route to clarification interrupt if ambiguous and not yet clarified."""
    if state.get("is_ambiguous") and not state.get("clarification_completed"):
        return "clarify_request"
    return "create_search_plan"


def route_after_plan_approval(state: AgentState) -> str:
    """Block job collection until search plan is approved, or abort cleanly on cancel."""
    if state.get("plan_approved"):
        return "collect_jobs"
    if any("aborted" in e.lower() for e in (state.get("errors") or [])):
        return "generate_report"
    return "approve_search_plan"


def route_after_collection(state: AgentState) -> str | list[str]:
    """Broaden up to 2 retries if relevant postings are below target floor; else fan out."""
    settings = get_settings()
    cleaned = state.get("cleaned_postings") or []
    plan = state.get("search_plan") or {}
    target = int(plan.get("target_postings") or settings.min_sufficient_postings)
    sufficiency_floor = min(target, settings.min_sufficient_postings)
    attempts = int(state.get("collection_attempts") or 0)
    status = state.get("collection_status") or ""

    if (
        len(cleaned) < sufficiency_floor
        and attempts <= settings.max_search_retries
        and status != "failed"
    ):
        return "broaden_search"
    return ["analyse_demand", "analyse_salary", "analyse_skills"]
