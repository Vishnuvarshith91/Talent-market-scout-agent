"""Job collection (@tool bound to LLM), relevance/dedup, and 2-step broadening."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.analysis.dedup import deduplicate_postings, filter_relevant_postings
from src.config.settings import get_settings
from src.graph.state import AgentState
from src.models.schemas import JobPosting, SearchPlan
from src.services.llm_factory import get_chat_model
from src.tools.adzuna_tool import search_adzuna_jobs

_ROLE_SYNONYMS: dict[str, str] = {
    "data analyst": "business intelligence analyst",
    "software engineer": "software developer",
    "backend engineer": "backend developer",
    "frontend engineer": "frontend developer",
    "ml engineer": "machine learning engineer",
    "devops engineer": "site reliability engineer",
    "product manager": "technical product manager",
}


def _enrich_query_text(base_title: str, plan: SearchPlan) -> str:
    """Include optional seniority and work_mode constraints when present."""
    parts = [base_title.strip()]
    lower = base_title.lower()
    if plan.seniority and plan.seniority.lower() not in lower:
        parts.append(plan.seniority.strip())
    if plan.work_mode and plan.work_mode != "onsite" and plan.work_mode.lower() not in lower:
        parts.append(plan.work_mode)
    return " ".join(parts).strip()


def _invoke_tool_calls(
    plan: SearchPlan,
    llm: BaseChatModel,
    prior_query_keys: set[str],
    is_retry: bool,
) -> tuple[list[JobPosting], list[str], list[str], list[str]]:
    """Use bound @tool on initial attempt; execute broadened variants deterministically on retries."""
    settings = get_settings()
    target_cap = min(plan.target_postings, settings.max_postings)
    warnings: list[str] = []
    tool_calls: list[dict] = []

    if not is_retry:
        try:
            bound = llm.bind_tools([search_adzuna_jobs], tool_choice="search_adzuna_jobs")
        except TypeError:
            bound = llm.bind_tools([search_adzuna_jobs])
        enriched_variants = [_enrich_query_text(t, plan) for t in plan.title_variants]
        msg = (
            f"Call search_adzuna_jobs for 1-2 queries from this approved plan:\n"
            f"Title variants: {enriched_variants}\nLocation: {plan.location}\n"
            f"Country: {plan.country}\nMax days old: {plan.date_days}\n"
            f"Max results: {target_cap}"
        )
        try:
            response = bound.invoke(
                [
                    SystemMessage(
                        content=(
                            "You MUST invoke the search_adzuna_jobs tool directly using the approved "
                            "country, location, max_days_old, and max_results. Do not reply with prose."
                        )
                    ),
                    HumanMessage(content=msg),
                ]
            )
            tool_calls = getattr(response, "tool_calls", None) or []
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Tool-calling model error ({exc}); using deterministic plan execution.")

    if not tool_calls:
        if not is_retry:
            warnings.append("Model did not emit tool calls; executed approved SearchPlan queries directly.")
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "what": _enrich_query_text(title, plan),
                    "where": plan.location,
                    "country": plan.country,
                    "max_days_old": plan.date_days,
                    "max_results": target_cap,
                },
            }
            for title in plan.title_variants[:3]
        ]

    collected: list[JobPosting] = []
    queries_used: list[str] = []
    new_keys: list[str] = []

    for idx, call in enumerate(tool_calls[:3]):
        raw_args = dict(call.get("args") or {})
        fallback_title = _enrich_query_text(plan.title_variants[min(idx, len(plan.title_variants) - 1)], plan)
        what = str(raw_args.get("what") or "").strip() or fallback_title
        where = str(raw_args.get("where") or "").strip() if not is_retry else plan.location
        if where.lower() == "unspecified location":
            where = ""
        elif not where:
            where = plan.location

        country = plan.country
        q_key = f"{what.lower()}|{where.lower()}|{country.lower()}|{plan.date_days}"
        if q_key in prior_query_keys:
            continue
        prior_query_keys.add(q_key)
        new_keys.append(q_key)

        args = {
            "what": what,
            "where": where,
            "country": country,
            "max_days_old": plan.date_days,
            "max_results": target_cap,
        }
        queries_used.append(f"{what} @ {where or 'country-wide'} ({country}, {plan.date_days}d, max {target_cap})")
        records = search_adzuna_jobs.invoke(args)
        collected.extend(JobPosting.model_validate(r) for r in records)
        if len(collected) >= target_cap:
            break

    return collected, queries_used, new_keys, warnings


def collect_jobs(state: AgentState, llm: BaseChatModel | None = None) -> dict:
    """Collect, relevance-filter, and deduplicate real postings from Adzuna."""
    settings = get_settings()
    plan = SearchPlan.model_validate(state["search_plan"])
    attempt = int(state.get("collection_attempts") or 0) + 1
    existing_raw = [JobPosting.model_validate(p) for p in (state.get("raw_postings") or [])]
    prev_queries = list(state.get("search_queries_used") or [])
    prior_keys = set(state.get("executed_query_keys") or [])
    prev_raw_total = int(state.get("raw_retrieved_count") or len(existing_raw))
    model = llm or get_chat_model(settings)

    try:
        new_postings, new_queries, new_keys, warnings = _invoke_tool_calls(
            plan, model, prior_keys, is_retry=(attempt > 1)
        )
        combined_raw = existing_raw + new_postings
        total_retrieved = prev_raw_total + len(new_postings)
        relevant, dropped_irrelevant = filter_relevant_postings(combined_raw, plan.title_variants)
        cleaned = deduplicate_postings(relevant)[: settings.max_postings]
        target_floor = min(plan.target_postings, settings.min_sufficient_postings)
        status = "success" if len(cleaned) >= target_floor else "partial"
        return {
            "collection_attempts": attempt,
            "search_queries_used": prev_queries + new_queries,
            "executed_query_keys": list(state.get("executed_query_keys") or []) + new_keys,
            "raw_retrieved_count": total_retrieved,
            "irrelevant_dropped_count": dropped_irrelevant,
            "raw_postings": [p.model_dump() for p in combined_raw[-settings.max_postings :]],
            "cleaned_postings": [p.model_dump() for p in cleaned],
            "collection_status": status,
            "warnings": warnings,
        }
    except Exception as exc:  # noqa: BLE001
        relevant, dropped_irrelevant = filter_relevant_postings(existing_raw, plan.title_variants)
        cleaned = deduplicate_postings(relevant)[: settings.max_postings]
        return {
            "collection_attempts": attempt,
            "search_queries_used": prev_queries,
            "executed_query_keys": list(state.get("executed_query_keys") or []),
            "raw_retrieved_count": prev_raw_total,
            "irrelevant_dropped_count": dropped_irrelevant,
            "raw_postings": [p.model_dump() for p in existing_raw],
            "cleaned_postings": [p.model_dump() for p in cleaned],
            "collection_status": "failed" if not cleaned else "partial",
            "errors": [f"Adzuna collection failed on attempt {attempt}: {exc}"],
        }


def broaden_search(state: AgentState) -> dict:
    """Two-step controlled relaxation ladder when relevant unique postings are too few."""
    plan = SearchPlan.model_validate(state["search_plan"])
    attempts = int(state.get("collection_attempts") or 1)
    assumptions: list[str] = []

    # Step 1: relax seniority/work_mode, expand lookback, add synonym/short title
    if plan.seniority:
        assumptions.append(f"Dropped seniority filter '{plan.seniority}' during search broadening.")
        plan.seniority = None
    if plan.work_mode and plan.work_mode != "onsite":
        assumptions.append(f"Dropped work_mode filter '{plan.work_mode}' during search broadening.")
        plan.work_mode = None

    new_days = min(90 if attempts >= 2 else 60, plan.date_days + 15)
    if new_days != plan.date_days:
        assumptions.append(f"Broadened search window from {plan.date_days} to {new_days} days due to low volume.")
        plan.date_days = new_days

    broad_titles = list(plan.title_variants)
    primary = plan.title_variants[0]
    synonym = _ROLE_SYNONYMS.get(primary.lower())
    if synonym and synonym.title() not in broad_titles:
        broad_titles.insert(0, synonym.title())
        assumptions.append(f"Added broader title synonym '{synonym.title()}'.")
    words = primary.split()
    if len(words) > 2:
        short = " ".join(words[-2:])
        if short not in broad_titles:
            broad_titles.insert(0, short)
            assumptions.append(f"Added shorter title variant '{short}'.")
    elif len(words) == 2 and words[-1] not in broad_titles:
        broad_titles.append(words[-1])
        assumptions.append(f"Added broader core role keyword '{words[-1]}'.")
    plan.title_variants = broad_titles[:4]

    # Step 2: widen city/metro to region or country-wide
    if attempts >= 2 and plan.location:
        if "," in plan.location:
            broad_loc = plan.location.split(",")[-1].strip() or ""
            assumptions.append(f"Broadened search location from '{plan.location}' to '{broad_loc}'.")
            plan.location = broad_loc
        else:
            assumptions.append(f"Broadened search from '{plan.location}' to country-wide ({plan.country.upper()}).")
            plan.location = ""

    return {"search_plan": plan.model_dump(), "assumptions": assumptions}
