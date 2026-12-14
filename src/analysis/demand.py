"""Deterministic demand and recency analysis."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from src.models.schemas import ConfidenceLevel, DemandAnalysis, EmployerCount, JobPosting


def confidence_for_count(count: int) -> ConfidenceLevel:
    if count >= 30:
        return "High"
    if count >= 10:
        return "Medium"
    return "Low"


def _parse_iso(dt_str: str | None) -> datetime | None:
    if not dt_str:
        return None
    try:
        dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def compute_demand_analysis(
    postings: list[JobPosting],
    now: datetime | None = None,
) -> DemandAnalysis:
    """Compute volume, recency, true employer count, and confidence deterministically."""
    total = len(postings)
    if total == 0:
        return DemandAnalysis(
            status="ok",
            total_postings=0,
            unique_employers_count=0,
            confidence="Low",
            summary="No relevant postings were collected for this query.",
        )

    ref_now = now or datetime.now(timezone.utc)
    cutoff_7d = ref_now - timedelta(days=7)
    cutoff_14d = ref_now - timedelta(days=14)
    recent_7d = 0
    recent_14d = 0
    employers: Counter[str] = Counter()

    for p in postings:
        dt = _parse_iso(p.created)
        if dt is not None:
            if dt >= cutoff_7d:
                recent_7d += 1
            if dt >= cutoff_14d:
                recent_14d += 1
        company = p.company.strip() or "Unknown"
        if company.lower() != "unknown":
            employers[company] += 1

    unique_emp_count = len(employers)
    top_emp = [EmployerCount(company=name, count=cnt) for name, cnt in employers.most_common(5)]
    conf = confidence_for_count(total)
    summary = (
        f"Collected {total} unique postings ({recent_7d} within 7 days, "
        f"{recent_14d} within 14 days) across {unique_emp_count} named employers."
    )
    return DemandAnalysis(
        status="ok",
        total_postings=total,
        recent_7d_count=recent_7d,
        recent_14d_count=recent_14d,
        unique_employers_count=unique_emp_count,
        top_employers=top_emp,
        confidence=conf,
        summary=summary,
    )
