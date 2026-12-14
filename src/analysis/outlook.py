"""Explicit rule-based hiring outlook, narrative verification, and market synthesis."""

from __future__ import annotations

import re

from src.analysis.salary import format_currency
from src.models.schemas import (
    DemandAnalysis,
    HiringOutlookLabel,
    HiringRequest,
    InsightItem,
    MarketSynthesis,
    SalaryAnalysis,
    SkillsAnalysis,
)


def classify_hiring_outlook(
    demand: DemandAnalysis,
    salary: SalaryAnalysis,
    skills: SkillsAnalysis,
) -> tuple[HiringOutlookLabel, str]:
    """Classify hiring outlook via explicit, testable rules over true sample indicators."""
    if demand.status != "ok" or demand.total_postings == 0:
        return (
            "Competitive",
            "Zero verified postings available; defaulting to Competitive strictly as a low-evidence placeholder—treat as inconclusive.",
        )

    total = demand.total_postings
    employer_count = demand.unique_employers_count or len(demand.top_employers)
    recent_ratio = demand.recent_14d_count / total if total else 0.0
    skill_count = len(skills.top_skills) if skills.status == "ok" else 0
    high_disclosure = salary.status == "ok" and salary.disclosure_rate >= 0.4

    if total >= 60 and employer_count >= 4 and (recent_ratio >= 0.5 or skill_count >= 10):
        return (
            "Hard to fill",
            f"High vacancy volume ({total} postings across {employer_count} distinct employers, "
            f"{recent_ratio:.0%} posted within 14 days) indicates intense competition for talent.",
        )

    if total < 20 and recent_ratio < 0.4:
        return (
            "Favourable",
            f"Modest active demand ({total} unique postings across {employer_count} employers, {recent_ratio:.0%} recent) "
            "suggests employers face lower competition relative to standard hiring cycles.",
        )

    pay_note = (
        f" with {salary.disclosure_rate:.0%} pay transparency"
        if high_disclosure
        else " with limited salary transparency"
    )
    return (
        "Competitive",
        f"Active demand ({total} postings across {employer_count} employers, {recent_ratio:.0%} within 14 days)"
        f"{pay_note} means competitive compensation and targeted skill positioning matter.",
    )


def validate_narrative(
    text: str | None,
    demand: DemandAnalysis,
    outlook: HiringOutlookLabel,
) -> str | None:
    """Reject LLM narratives that contradict the deterministic outlook or posting count."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    other_labels = {"favourable", "competitive", "hard to fill"} - {outlook.lower()}
    if any(lbl in lower for lbl in other_labels):
        return None
    if demand.status == "ok" and demand.total_postings == 0:
        if not any(tok in lower for tok in ("0", "zero", "no ", "insufficient", "none")):
            return None
    elif demand.status == "ok" and demand.total_postings > 0:
        # Catch wildly mismatched posting counts if the LLM mentions a specific posting count
        for match in re.findall(r"(\d+)\s+(?:unique\s+)?(?:job\s+)?postings", lower):
            num = int(match)
            if num != demand.total_postings:
                return None
    return cleaned


def build_deterministic_synthesis(
    request: HiringRequest,
    demand: DemandAnalysis,
    salary: SalaryAnalysis,
    skills: SkillsAnalysis,
    narrative_summary: str | None = None,
) -> MarketSynthesis:
    """Combine branch outputs into a validated MarketSynthesis."""
    outlook, reason = classify_hiring_outlook(demand, salary, skills)

    suggested_title = request.role
    if request.seniority and request.seniority.lower() not in request.role.lower():
        suggested_title = f"{request.seniority} {request.role}"

    if (
        salary.status == "ok"
        and salary.sample_size >= 5
        and salary.p25_salary is not None
        and salary.p75_salary is not None
    ):
        p25_s = format_currency(salary.p25_salary, salary.currency, include_lpa=False)
        p75_s = format_currency(salary.p75_salary, salary.currency, include_lpa=False)
        med_s = format_currency(salary.median_salary, salary.currency)
        suggested_band = f"{p25_s} – {p75_s} annual (median {med_s}, n={salary.sample_size})"
    elif salary.status == "ok" and salary.sample_size > 0 and salary.median_salary is not None:
        med_s = format_currency(salary.median_salary, salary.currency)
        suggested_band = f"Directional only: ~{med_s} annual (thin sample n={salary.sample_size})"
    else:
        suggested_band = "Insufficient employer-disclosed salary data to recommend a band."

    priority_skills = [s.skill for s in skills.top_skills[:6]] if skills.status == "ok" else []

    insights: list[InsightItem] = [
        InsightItem(
            dimension="demand",
            finding=demand.summary if demand.status == "ok" else f"Demand analysis unavailable: {demand.error or 'unknown error'}.",
            evidence_count=demand.total_postings if demand.status == "ok" else 0,
            confidence=demand.confidence if demand.status == "ok" else "Low",
        ),
        InsightItem(
            dimension="compensation",
            finding=salary.summary if salary.status == "ok" else f"Salary analysis unavailable: {salary.error or 'unknown error'}.",
            evidence_count=salary.sample_size if salary.status == "ok" else 0,
            confidence=salary.confidence if salary.status == "ok" else "Low",
        ),
        InsightItem(
            dimension="skills",
            finding=skills.summary if skills.status == "ok" else f"Skills analysis unavailable: {skills.error or 'unknown error'}.",
            evidence_count=skills.analysed_postings if skills.status == "ok" else 0,
            confidence=skills.confidence if skills.status == "ok" else "Low",
        ),
    ]

    loc_label = request.location or f"country-wide ({request.country.upper()})"
    fallback_summary = (
        f"Market scan for {suggested_title} in {loc_label} analysed "
        f"{demand.total_postings} unique postings. Hiring outlook is {outlook}: {reason}"
    )
    validated_narrative = validate_narrative(narrative_summary, demand, outlook)

    return MarketSynthesis(
        hiring_outlook=outlook,
        outlook_reason=reason,
        executive_summary=validated_narrative or fallback_summary,
        suggested_title=suggested_title,
        suggested_salary_band=suggested_band,
        priority_skills=priority_skills,
        insights=insights,
    )
