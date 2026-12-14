"""JSON and Markdown report renderer built strictly from validated FinalReport."""

from __future__ import annotations

from src.analysis.salary import format_currency
from src.models.schemas import FinalReport


def render_markdown_report(report: FinalReport) -> str:
    """Render recruiter-friendly Markdown strictly mirroring the validated FinalReport."""
    req = report.request
    col = report.collection
    syn = report.synthesis
    dem = report.demand
    sal = report.salary
    skl = report.skills
    notes = report.run_notes

    loc_display = req.location or f"Country-wide ({req.country.upper()})"
    lines: list[str] = [
        f"# Talent Market Brief: {syn.suggested_title} — {loc_display}",
        "",
        "## Executive Summary",
        syn.executive_summary,
        "",
        f"**Hiring Outlook:** `{syn.hiring_outlook}` — {syn.outlook_reason}",
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {syn.suggested_title}",
        f"- **Salary Band:** {syn.suggested_salary_band}",
        f"- **Priority Skills:** {', '.join(syn.priority_skills) if syn.priority_skills else 'Unavailable'}",
        "",
        "## Key Insights",
    ]

    for item in syn.insights:
        lines.append(
            f"- **[{item.dimension.title()} | Confidence: {item.confidence} | n={item.evidence_count}]** {item.finding}"
        )

    lines.extend(["", "## Demand & Volume"])
    if dem.status == "ok":
        lines.append(f"- **Unique Postings Analysed:** {dem.total_postings} (Confidence: {dem.confidence})")
        lines.append(f"- **Distinct Named Employers:** {dem.unique_employers_count}")
        lines.append(f"- **Recency:** {dem.recent_7d_count} in last 7 days; {dem.recent_14d_count} in last 14 days")
        if dem.top_employers:
            top_str = ", ".join(f"{e.company} ({e.count})" for e in dem.top_employers)
            lines.append(f"- **Top Hiring Employers:** {top_str}")
    else:
        lines.append(f"- *Unavailable:* {dem.error or 'Branch failed'}")

    denom = dem.total_postings if dem.status == "ok" else col.unique_relevant_count
    lines.extend(["", "## Compensation"])
    if sal.status == "ok":
        lines.append(
            f"- **Disclosed Comparable Sample:** {sal.sample_size}/{denom} "
            f"({sal.disclosure_rate:.0%}, Confidence: {sal.confidence})"
        )
        if sal.median_salary is not None:
            minmax = ""
            if sal.min_salary is not None and sal.max_salary is not None:
                min_s = format_currency(sal.min_salary, sal.currency, include_lpa=False)
                max_s = format_currency(sal.max_salary, sal.currency, include_lpa=False)
                minmax = f" (Min {min_s} – Max {max_s})"
            p25_s = format_currency(sal.p25_salary, sal.currency, include_lpa=False)
            med_s = format_currency(sal.median_salary, sal.currency)
            p75_s = format_currency(sal.p75_salary, sal.currency, include_lpa=False)
            lines.append(
                f"- **Annualized Range ({sal.currency}):** P25 {p25_s} | "
                f"Median {med_s} | P75 {p75_s}{minmax}"
            )
        if sal.predicted_excluded_count:
            lines.append(f"- **Excluded Predicted Salaries:** {sal.predicted_excluded_count}")
        if sal.mixed_currency_excluded_count:
            lines.append(f"- **Excluded Non-Matching Currency Records:** {sal.mixed_currency_excluded_count}")
    else:
        lines.append(f"- *Unavailable:* {sal.error or 'Branch failed'}")

    lines.extend(["", "## Top Requested Skills"])
    if skl.status == "ok" and skl.top_skills:
        lines.append(
            f"*Analysed {skl.analysed_postings} postings (Confidence: {skl.confidence}); each skill counted once per posting.*"
        )
        lines.append("")
        lines.append("| Skill | Postings | Share |")
        lines.append("|---|---:|---:|")
        for s in skl.top_skills:
            lines.append(f"| {s.skill} | {s.count} | {s.percentage:.1f}% |")
    elif skl.status == "ok":
        lines.append("- No standard skills detected in collected snippets.")
    else:
        lines.append(f"- *Unavailable:* {skl.error or 'Branch failed'}")

    lines.extend(["", "## Run Notes & Limitations"])
    lines.append(
        f"- **Collection ({col.source}):** {col.retrieved_count} retrieved -> {col.unique_relevant_count} unique relevant "
        f"(dropped {col.irrelevant_dropped_count} off-topic) across {notes.collection_attempts} attempt(s) [{col.status}]"
    )
    if notes.search_queries_used:
        lines.append(f"- **Queries:** {', '.join(notes.search_queries_used)}")
    if notes.clarification_questions:
        lines.append("- **Clarification Exchange:**")
        for idx, q in enumerate(notes.clarification_questions):
            ans = notes.clarification_answers[idx] if idx < len(notes.clarification_answers) else "No answer"
            lines.append(f"  - Q: {q} -> A: {ans}")
    for label, bucket in (
        ("Assumptions", notes.assumptions),
        ("Limitations", notes.limitations),
        ("Warnings", notes.warnings),
        ("Errors", notes.errors),
    ):
        if bucket:
            lines.append(f"- **{label}:**")
            for entry in bucket:
                lines.append(f"  - {entry}")

    return "\n".join(lines).strip() + "\n"
