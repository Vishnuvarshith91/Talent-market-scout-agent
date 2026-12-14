"""Search planning and human-in-the-loop approval nodes."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from src.config.settings import get_settings
from src.graph.state import AgentState
from src.models.schemas import HiringRequest, SearchPlan
from src.services.llm_factory import get_chat_model, invoke_structured
from src.tools.adzuna_client import normalize_location_name, resolve_country


def create_search_plan(state: AgentState, llm: BaseChatModel | None = None) -> dict:
    """Generate a structured SearchPlan preserving all HiringRequest and user-requested bounds."""
    settings = get_settings()
    req = HiringRequest.model_validate(state["hiring_request"])
    req_days = max(1, min(90, int(state.get("requested_date_days") or 30)))
    req_target = max(10, min(settings.max_postings, int(state.get("requested_target_postings") or 50)))
    model = llm or get_chat_model(settings)

    prompt = (
        f"Role: {req.role}\nLocation: {req.location or 'country-wide'}\nCountry: {req.country}\n"
        f"Seniority: {req.seniority or 'Any'}\nWork mode: {req.work_mode or 'Any'}\n"
        f"Currency: {req.currency or 'Default'}\n"
        f"Propose 2 to 3 clean job-title variants (without parentheses), date_days ({req_days}), "
        f"and target_postings ({req_target})."
    )
    warnings: list[str] = []
    try:
        plan = invoke_structured(
            model,
            SearchPlan,
            [
                SystemMessage(content="Create a concise job-board SearchPlan matching the schema."),
                HumanMessage(content=prompt),
            ],
            max_retries=1,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Search plan used deterministic fallback ({exc}).")
        plan = SearchPlan(
            title_variants=[req.role],
            location=req.location,
            country=req.country,
            date_days=req_days,
            target_postings=req_target,
            seniority=req.seniority,
            work_mode=req.work_mode,
        )

    plan.location = normalize_location_name(plan.location.strip() or req.location)
    plan.country = resolve_country(
        plan.location or req.location,
        plan.country or req.country,
        prefer_explicit=not bool(plan.location),
    )
    plan.date_days = req_days if state.get("requested_date_days") else plan.date_days
    plan.target_postings = req_target if state.get("requested_target_postings") else min(plan.target_postings, settings.max_postings)
    # Do not let planner hallucinate seniority/work_mode filters not requested by the user
    plan.seniority = req.seniority
    plan.work_mode = req.work_mode
    if req.role and req.role not in plan.title_variants:
        plan.title_variants = [req.role, *plan.title_variants][:4]
    return {"search_plan": plan.model_dump(), "plan_approved": False, "warnings": warnings}


def approve_search_plan(state: AgentState) -> dict:
    """Pause via interrupt() so the user can approve, edit, or cleanly abort the SearchPlan."""
    current = SearchPlan.model_validate(state["search_plan"])
    decision = interrupt({"type": "plan_approval", "search_plan": current.model_dump()})

    if isinstance(decision, bool):
        if not decision:
            return {"plan_approved": False, "errors": ["Run aborted by user during search-plan approval."]}
        return {"plan_approved": True}

    if isinstance(decision, dict):
        if decision.get("abort"):
            return {"plan_approved": False, "errors": ["Run aborted by user during search-plan approval."]}
        plan_data = decision.get("search_plan") if "search_plan" in decision else decision
        approved = bool(decision.get("approved", True))
        merged = {**current.model_dump(), **{k: v for k, v in plan_data.items() if k in SearchPlan.model_fields}}
        try:
            validated = SearchPlan.model_validate(merged)
        except ValidationError as exc:
            return {
                "plan_approved": False,
                "warnings": [f"Edited search plan failed validation ({exc}); please revise."],
            }
        validated.location = normalize_location_name(validated.location)
        user_edited_country = "country" in plan_data and bool(plan_data.get("country"))
        validated.country = resolve_country(
            validated.location, validated.country, prefer_explicit=user_edited_country
        )
        return {"search_plan": validated.model_dump(), "plan_approved": approved}

    return {"plan_approved": True}
