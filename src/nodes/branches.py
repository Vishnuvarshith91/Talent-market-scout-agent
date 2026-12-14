"""Parallel analysis branch nodes with independent error isolation and batched LLM fallbacks."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.analysis.demand import compute_demand_analysis
from src.analysis.salary import compute_salary_analysis, extract_salary_from_description
from src.analysis.skills import aggregate_skills
from src.config.settings import get_settings
from src.graph.state import AgentState
from src.models.schemas import (
    DemandAnalysis,
    HiringRequest,
    JobPosting,
    SalaryAnalysis,
    SkillsAnalysis,
)
from src.services.llm_factory import get_chat_model, invoke_structured


class _BatchSkillItem(BaseModel):
    index: int
    skills: list[str] = Field(default_factory=list)


class _BatchSkillsPayload(BaseModel):
    items: list[_BatchSkillItem] = Field(default_factory=list)


class _BatchSalaryItem(BaseModel):
    index: int
    salary_min: float | None = None
    salary_max: float | None = None
    currency: str | None = None
    period: str = "annual"
    raw_text: str = ""


class _BatchSalaryPayload(BaseModel):
    items: list[_BatchSalaryItem] = Field(default_factory=list)


def analyse_demand(state: AgentState) -> dict:
    """Demand analysis branch."""
    try:
        postings = [JobPosting.model_validate(p) for p in (state.get("cleaned_postings") or [])]
        result = compute_demand_analysis(postings)
        return {"demand_result": result.model_dump()}
    except Exception as exc:  # noqa: BLE001
        failed = DemandAnalysis(status="failed", error=str(exc))
        return {"demand_result": failed.model_dump(), "errors": [f"Demand branch failed: {exc}"]}


def _extract_salary_llm_batched(
    postings: list[JobPosting],
    llm: BaseChatModel,
    batch_size: int,
) -> tuple[list[JobPosting], list[str]]:
    """Bounded batched LLM salary extraction only for postings missing structured & regex salary."""
    missing_indices = [
        i
        for i, p in enumerate(postings)
        if not p.salary_is_predicted
        and p.salary_min is None
        and p.salary_max is None
        and extract_salary_from_description(p) is None
        and p.description.strip()
    ]
    if not missing_indices:
        return postings, []

    updated = [p.model_copy() for p in postings]
    warnings: list[str] = []
    for start in range(0, len(missing_indices), batch_size):
        chunk_ids = missing_indices[start : start + batch_size]
        lines = [
            f"[{idx}] ({updated[idx].country.upper()}) {updated[idx].title}: {updated[idx].description[:450]}"
            for idx in chunk_ids
        ]
        try:
            payload = invoke_structured(
                llm,
                _BatchSalaryPayload,
                [
                    SystemMessage(
                        content="Extract explicit employer-stated salary numbers only if clearly stated; otherwise return null."
                    ),
                    HumanMessage(content="\n".join(lines)),
                ],
                max_retries=1,
            )
            valid_ids = set(chunk_ids)
            for item in payload.items:
                if item.index in valid_ids and (item.salary_min or item.salary_max):
                    p = updated[item.index]
                    p.salary_min = item.salary_min
                    p.salary_max = item.salary_max
                    p.salary_currency = (item.currency or "").upper() or p.salary_currency
                    p.salary_period = item.period if item.period in {"annual", "monthly", "hourly"} else "annual"
                    p.raw_salary_text = item.raw_text or "LLM-extracted from snippet"
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"LLM salary fallback batch skipped ({exc}).")
    return updated, warnings


def analyse_salary(
    state: AgentState,
    llm: BaseChatModel | None = None,
    use_llm: bool | None = None,
) -> dict:
    """Salary analysis branch with accurate conversion assumptions."""
    try:
        settings = get_settings()
        postings = [JobPosting.model_validate(p) for p in (state.get("cleaned_postings") or [])]
        req = HiringRequest.model_validate(state["hiring_request"])
        warnings: list[str] = []

        run_llm = settings.enable_llm_salary_fallback if use_llm is None else use_llm
        if run_llm and postings:
            # Only invoke LLM fallback if deterministic fields/regex leave many postings without salary
            pre = compute_salary_analysis(postings, preferred_currency=req.currency)
            if pre.sample_size < 5:
                model = llm or get_chat_model(settings)
                postings, warnings = _extract_salary_llm_batched(postings, model, settings.batch_size)

        result = compute_salary_analysis(postings, preferred_currency=req.currency)
        assumptions: list[str] = []
        if result.range_count > 0:
            assumptions.append(f"Salary ranges ({result.range_count} postings) use midpoint (min+max)/2.")
        if result.predicted_excluded_count > 0:
            assumptions.append(f"Excluded {result.predicted_excluded_count} ML-predicted Adzuna salary records.")
        if result.monthly_converted_count > 0:
            assumptions.append(f"Annualized {result.monthly_converted_count} monthly salary observation(s) using x12.")
        if result.hourly_converted_count > 0:
            assumptions.append(f"Annualized {result.hourly_converted_count} hourly wage observation(s) using x2080.")
        if result.description_extracted_count > 0:
            assumptions.append(
                f"Extracted {result.description_extracted_count} disclosed salary observation(s) from job descriptions."
            )
        if result.mixed_currency_excluded_count > 0:
            assumptions.append(
                f"Excluded {result.mixed_currency_excluded_count} posting(s) with non-{result.currency} currency."
            )
        return {"salary_result": result.model_dump(), "assumptions": assumptions, "warnings": warnings}
    except Exception as exc:  # noqa: BLE001
        failed = SalaryAnalysis(status="failed", error=str(exc))
        return {"salary_result": failed.model_dump(), "errors": [f"Salary branch failed: {exc}"]}


def _extract_skills_llm_batched(
    postings: list[JobPosting],
    llm: BaseChatModel,
    batch_size: int,
) -> tuple[list[list[str]], list[str]]:
    """Extract skills in bounded batches so >200 postings stay inside context limits."""
    extra: list[list[str]] = [[] for _ in postings]
    warnings: list[str] = []
    for start in range(0, len(postings), batch_size):
        chunk = postings[start : start + batch_size]
        lines = [
            f"[{i}] {p.title}: {p.description[:600]}"
            for i, p in enumerate(chunk)
        ]
        try:
            payload = invoke_structured(
                llm,
                _BatchSkillsPayload,
                [
                    SystemMessage(content="Extract concise technical/domain skill names per posting index."),
                    HumanMessage(content="\n".join(lines)),
                ],
                max_retries=1,
            )
            for item in payload.items:
                if 0 <= item.index < len(chunk):
                    extra[start + item.index] = item.skills
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"LLM skill batch {start}-{start + len(chunk)} fell back to deterministic matching ({exc}).")
    return extra, warnings


def analyse_skills(
    state: AgentState,
    llm: BaseChatModel | None = None,
    use_llm: bool | None = None,
) -> dict:
    """Skills analysis branch with configurable LLM batching and per-posting deduplication."""
    try:
        settings = get_settings()
        postings = [JobPosting.model_validate(p) for p in (state.get("cleaned_postings") or [])]
        extra: list[list[str]] | None = None
        warnings: list[str] = []
        assumptions: list[str] = []

        run_llm = settings.enable_llm_skill_extraction if use_llm is None else use_llm
        if run_llm and postings:
            model = llm or get_chat_model(settings)
            extra, warnings = _extract_skills_llm_batched(postings, model, settings.batch_size)
            result = aggregate_skills(postings, extra_per_posting=extra)
        else:
            result = aggregate_skills(postings)
            if postings:
                assumptions.append("Skill extraction used curated deterministic alias matching across posting snippets.")
        return {"skills_result": result.model_dump(), "warnings": warnings, "assumptions": assumptions}
    except Exception as exc:  # noqa: BLE001
        failed = SkillsAnalysis(status="failed", error=str(exc))
        return {"skills_result": failed.model_dump(), "errors": [f"Skills branch failed: {exc}"]}
