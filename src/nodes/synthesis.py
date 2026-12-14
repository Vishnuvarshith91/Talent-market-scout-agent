"""Market synthesis and final report generation nodes."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.analysis.outlook import build_deterministic_synthesis, classify_hiring_outlook, validate_narrative
from src.config.settings import get_settings
from src.graph.state import AgentState
from src.models.schemas import (
    CollectionSummary,
    DemandAnalysis,
    FinalReport,
    HiringRequest,
    MarketSynthesis,
    RunNotes,
    SalaryAnalysis,
    SearchPlan,
    SkillsAnalysis,
)
from src.reporting.renderer import render_markdown_report
from src.services.llm_factory import get_chat_model, invoke_structured


class _SummaryNarrative(BaseModel):
    executive_summary: str


def synthesise_market(state: AgentState, llm: BaseChatModel | None = None, use_llm: bool = True) -> dict:
    """Combine branch outputs using deterministic outlook rules and verified narrative."""
    req = HiringRequest.model_validate(state["hiring_request"])
    demand = DemandAnalysis.model_validate(state.get("demand_result") or {"status": "failed", "error": "Not run"})
    salary = SalaryAnalysis.model_validate(state.get("salary_result") or {"status": "failed", "error": "Not run"})
    skills = SkillsAnalysis.model_validate(state.get("skills_result") or {"status": "failed", "error": "Not run"})

    outlook, _ = classify_hiring_outlook(demand, salary, skills)
    narrative: str | None = None
    warnings: list[str] = []

    if use_llm:
        try:
            model = llm or get_chat_model(get_settings())
            facts = (
                f"Role: {req.role}, Location: {req.location or req.country.upper()}\n"
                f"Verified Hiring Outlook: {outlook}\n"
                f"Demand: {demand.summary if demand.status == 'ok' else demand.error}\n"
                f"Salary: {salary.summary if salary.status == 'ok' else salary.error}\n"
                f"Skills: {skills.summary if skills.status == 'ok' else skills.error}"
            )
            res = invoke_structured(
                model,
                _SummaryNarrative,
                [
                    SystemMessage(
                        content=(
                            f"Write a 2-3 sentence recruiter market summary using ONLY the provided facts "
                            f"and keeping the exact hiring outlook '{outlook}'."
                        )
                    ),
                    HumanMessage(content=facts),
                ],
                max_retries=1,
            )
            if validate_narrative(res.executive_summary, demand, outlook) is None:
                warnings.append("LLM summary contradicted verified metrics; used deterministic summary template.")
            else:
                narrative = res.executive_summary
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Narrative summary fell back to deterministic template ({exc}).")

    synthesis = build_deterministic_synthesis(req, demand, salary, skills, narrative_summary=narrative)
    return {"market_synthesis": synthesis.model_dump(), "warnings": warnings}


def generate_report(state: AgentState) -> dict:
    """Validate FinalReport via Pydantic (using safe state access) and render matching Markdown."""
    settings = get_settings()
    req = HiringRequest.model_validate(
        state.get("hiring_request") or {"role": "Unspecified Role", "location": "", "country": "us"}
    )
    plan = SearchPlan.model_validate(
        state.get("search_plan") or {"title_variants": [req.role], "location": req.location, "country": req.country}
    )
    demand = DemandAnalysis.model_validate(
        state.get("demand_result") or {"status": "skipped", "error": "Demand branch not executed"}
    )
    salary = SalaryAnalysis.model_validate(
        state.get("salary_result") or {"status": "skipped", "error": "Salary branch not executed"}
    )
    skills = SkillsAnalysis.model_validate(
        state.get("skills_result") or {"status": "skipped", "error": "Skills branch not executed"}
    )

    syn_raw = state.get("market_synthesis")
    if syn_raw:
        synthesis = MarketSynthesis.model_validate(syn_raw)
    else:
        synthesis = build_deterministic_synthesis(req, demand, salary, skills)

    raw_count = int(state.get("raw_retrieved_count") or len(state.get("raw_postings") or []))
    unique_count = len(state.get("cleaned_postings") or [])
    irrelevant_dropped = int(state.get("irrelevant_dropped_count") or 0)
    attempts = int(state.get("collection_attempts") or 0)
    col_status = state.get("collection_status") or ("skipped" if attempts == 0 else "unknown")

    collection = CollectionSummary(
        source="adzuna",
        retrieved_count=raw_count,
        unique_relevant_count=unique_count,
        irrelevant_dropped_count=irrelevant_dropped,
        retries=max(0, attempts - 1),
        status=col_status,
    )

    limitations = list(state.get("limitations") or [])
    target_floor = min(plan.target_postings, settings.min_sufficient_postings)
    if unique_count < target_floor:
        limitations.append(
            f"Sample size is small ({unique_count} unique relevant postings < threshold {target_floor}); treat findings as directional."
        )
    if irrelevant_dropped > 0:
        limitations.append(f"Filtered out {irrelevant_dropped} off-topic Adzuna posting(s) that lacked target role keywords.")
    if any(b.status != "ok" for b in (demand, salary, skills)):
        limitations.append("One or more analysis branches failed or were skipped; partial results are presented.")
    limitations.append("Job postings reflect active online listings, not total candidate supply.")

    run_notes = RunNotes(
        clarification_questions=list(state.get("clarification_questions") or []),
        clarification_answers=list(state.get("clarification_answers") or []),
        search_queries_used=list(state.get("search_queries_used") or []),
        collection_attempts=attempts,
        raw_count=raw_count,
        unique_count=unique_count,
        assumptions=list(dict.fromkeys(state.get("assumptions") or [])),
        limitations=list(dict.fromkeys(limitations)),
        warnings=list(dict.fromkeys(state.get("warnings") or [])),
        errors=list(dict.fromkeys(state.get("errors") or [])),
    )

    report = FinalReport(
        request=req,
        search_plan=plan,
        collection=collection,
        demand=demand,
        salary=salary,
        skills=skills,
        synthesis=synthesis,
        run_notes=run_notes,
    )
    markdown = render_markdown_report(report)
    return {"final_report": report.model_dump(), "report_markdown": markdown}
