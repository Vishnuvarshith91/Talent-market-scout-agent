"""Deterministic compensation parsing, multi-currency extraction, INR/LPA formatting, and statistics."""

from __future__ import annotations

import re
from collections import Counter
import numpy as np

from src.models.schemas import ConfidenceLevel, JobPosting, SalaryAnalysis
from src.tools.adzuna_client import default_currency_for_country

PERIOD_MULTIPLIERS: dict[str, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "hourly": 2080.0,
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "INR": "₹",
    "USD": "$",
    "GBP": "£",
    "EUR": "€",
    "CAD": "CAD ",
    "AUD": "AUD ",
}

# Require explicit LPA or salary context before Lakhs/Lacs so '10 lacs users' does not match.
_LPA_RE = re.compile(
    r"(?:(?:salary|ctc|pay|compensation|package|remuneration)\s*(?:is|:|of|up\s*to|around)?\s*)?"
    r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:[-–to]+\s*(\d+(?:\.\d+)?))?\s*"
    r"(?:lpa\b|(?:lakhs?|lacs?)\s*(?:per\s*annum|p\.a\.|pa|ctc|salary|package)\b)",
    re.I,
)
_INR_ABS_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]{4,})\s*(?:[-–to]+\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]{4,}))?(?:\s*(?:per\s*month|/\s*mo(?:nth)?|p\.m\.))?",
    re.I,
)
_MULTI_CURR_RE = re.compile(
    r"(?P<curr>USD|CAD|AUD|GBP|EUR|\$|£|€)\s*(?P<min>\d+(?:[.,]\d+)?)(?P<k1>k)?\s*"
    r"(?:[-–to]+\s*(?:USD|CAD|AUD|GBP|EUR|\$|£|€)?\s*(?P<max>\d+(?:[.,]\d+)?)(?P<k2>k)?)?"
    r"(?P<unit>\s*(?:/\s*hr|per\s*hour|hourly|/\s*mo(?:nth)?|per\s*month|/\s*yr|per\s*year|annually))?",
    re.I,
)

_SYM_MAP = {"$": "USD", "£": "GBP", "€": "EUR"}


def format_indian_number(amount: float) -> str:
    """Format integer amount using Indian numbering (e.g. 1525000 -> 15,25,000)."""
    n = int(round(amount))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}{','.join(reversed(groups))},{last3}"


def format_currency(amount: float | None, currency: str | None, include_lpa: bool = True) -> str:
    """Format monetary values, using ₹ + LPA for INR."""
    if amount is None:
        return "N/A"
    curr = (currency or "USD").upper()
    if curr == "INR":
        formatted = f"₹{format_indian_number(amount)}"
        if include_lpa and amount >= 100_000:
            return f"{formatted} (₹{amount / 100_000.0:.2f} LPA)"
        return formatted
    sym = CURRENCY_SYMBOLS.get(curr, f"{curr} ")
    return f"{sym}{amount:,.0f}"


def salary_confidence(sample_size: int) -> ConfidenceLevel:
    if sample_size >= 10:
        return "High"
    if sample_size >= 5:
        return "Medium"
    return "Low"


def _is_plausible_annual(val: float, currency: str) -> bool:
    if currency == "INR":
        return 50_000.0 <= val <= 50_000_000.0
    return 12_000.0 <= val <= 2_000_000.0


def extract_salary_from_description(posting: JobPosting) -> tuple[float, float | None, str, str] | None:
    """Extract (annual_min, annual_max, currency, period_used) from description when structured fields are null."""
    if not posting.description:
        return None
    if posting.country.lower() == "in":
        m_lpa = _LPA_RE.search(posting.description)
        if m_lpa:
            low = float(m_lpa.group(1)) * 100_000.0
            high = float(m_lpa.group(2)) * 100_000.0 if m_lpa.group(2) else None
            if _is_plausible_annual(low, "INR"):
                return low, high, "INR", "annual"
        m_abs = _INR_ABS_RE.search(posting.description)
        if m_abs:
            low = float(m_abs.group(1).replace(",", ""))
            high = float(m_abs.group(2).replace(",", "")) if m_abs.group(2) else None
            is_monthly = bool(re.search(r"month|/\s*mo|p\.m\.", m_abs.group(0), re.I))
            mult = 12.0 if is_monthly else 1.0
            low_ann = low * mult
            high_ann = high * mult if high is not None else None
            if _is_plausible_annual(low_ann, "INR"):
                return low_ann, high_ann, "INR", "monthly" if is_monthly else "annual"

    m_mc = _MULTI_CURR_RE.search(posting.description)
    if m_mc:
        raw_c = m_mc.group("curr").upper()
        curr = _SYM_MAP.get(raw_c, raw_c)
        if curr == "USD" and posting.country.lower() in {"ca", "au"} and raw_c == "$":
            curr = default_currency_for_country(posting.country)
        low_num = float(m_mc.group("min").replace(",", ""))
        if m_mc.group("k1"):
            low_num *= 1000.0
        max_raw = m_mc.group("max")
        high_num = float(max_raw.replace(",", "")) if max_raw else None
        if high_num is not None and (m_mc.group("k2") or (m_mc.group("k1") and high_num < 1000)):
            high_num *= 1000.0

        unit = (m_mc.group("unit") or "").lower()
        if any(tok in unit for tok in ("hr", "hour")):
            period = "hourly"
            mult = PERIOD_MULTIPLIERS["hourly"]
        elif any(tok in unit for tok in ("mo", "month")):
            period = "monthly"
            mult = PERIOD_MULTIPLIERS["monthly"]
        else:
            period = "annual"
            mult = 1.0
            # Treat small numbers without 'k' + explicit '/hr' edge or check plausibility
            if low_num <= 250 and not m_mc.group("k1"):
                period = "hourly"
                mult = PERIOD_MULTIPLIERS["hourly"]

        low_ann = low_num * mult
        high_ann = high_num * mult if high_num is not None else None
        if _is_plausible_annual(low_ann, curr):
            return low_ann, high_ann, curr, period
    return None


def _annualized_observation(posting: JobPosting) -> tuple[float, bool, str] | None:
    """Return (annual_midpoint, is_range, period) for structured salary fields."""
    if posting.salary_period not in PERIOD_MULTIPLIERS:
        return None
    mult = PERIOD_MULTIPLIERS[posting.salary_period]
    s_min, s_max = posting.salary_min, posting.salary_max
    if s_min is not None and s_max is not None:
        raw, is_range = (s_min + s_max) / 2.0, (s_min != s_max)
    elif s_min is not None:
        raw, is_range = s_min, False
    elif s_max is not None:
        raw, is_range = s_max, False
    else:
        return None
    if raw <= 0:
        return None
    annual = raw * mult
    curr = (posting.salary_currency or default_currency_for_country(posting.country)).upper()
    if not _is_plausible_annual(annual, curr):
        return None
    return annual, is_range, posting.salary_period


def compute_salary_analysis(
    postings: list[JobPosting],
    preferred_currency: str | None = None,
) -> SalaryAnalysis:
    """Compute comparable annual compensation percentiles without mixing currencies."""
    total = len(postings)
    if total == 0:
        return SalaryAnalysis(
            status="ok",
            confidence="Low",
            summary="No postings available for compensation analysis.",
        )

    predicted_excluded = 0
    by_currency: dict[str, list[tuple[float, bool, str, bool]]] = {}

    for p in postings:
        if p.salary_is_predicted:
            predicted_excluded += 1
            continue

        obs = _annualized_observation(p)
        from_desc = False
        if obs is not None and p.salary_currency:
            val, is_range, period = obs
            curr = p.salary_currency.upper()
        elif p.salary_min is None and p.salary_max is None:
            desc_match = extract_salary_from_description(p)
            if not desc_match:
                continue
            low, high, curr, period = desc_match
            val = (low + high) / 2.0 if high is not None else low
            is_range = high is not None and high != low
            from_desc = True
        else:
            continue

        by_currency.setdefault(curr, []).append((val, is_range, period, from_desc))

    if not by_currency:
        return SalaryAnalysis(
            status="ok",
            predicted_excluded_count=predicted_excluded,
            disclosure_rate=0.0,
            confidence="Low",
            summary=(
                f"No employer-disclosed comparable salaries found across {total} postings "
                f"({predicted_excluded} predicted-salary records excluded)."
            ),
        )

    pref = preferred_currency.upper() if preferred_currency else None
    if pref and pref in by_currency:
        target_currency = pref
    else:
        counts = Counter({c: len(vals) for c, vals in by_currency.items()})
        target_currency = counts.most_common(1)[0][0]

    records = by_currency[target_currency]
    values = [r[0] for r in records]
    range_count = sum(1 for r in records if r[1])
    monthly_count = sum(1 for r in records if r[2] == "monthly")
    hourly_count = sum(1 for r in records if r[2] == "hourly")
    desc_count = sum(1 for r in records if r[3])

    mixed_excluded = sum(len(v) for c, v in by_currency.items() if c != target_currency)
    arr = np.array(values, dtype=float)
    sample_size = len(values)
    disclosure_rate = round(sample_size / total, 4)

    p25, median, p75 = np.percentile(arr, [25, 50, 75])
    conf = salary_confidence(sample_size)
    med_str = format_currency(float(median), target_currency)
    p25_str = format_currency(float(p25), target_currency, include_lpa=False)
    p75_str = format_currency(float(p75), target_currency, include_lpa=False)
    summary = (
        f"{sample_size}/{total} postings ({disclosure_rate:.0%}) disclose {target_currency} pay; "
        f"annualized median is {med_str} (IQR {p25_str} – {p75_str})."
    )

    return SalaryAnalysis(
        status="ok",
        currency=target_currency,
        sample_size=sample_size,
        predicted_excluded_count=predicted_excluded,
        mixed_currency_excluded_count=mixed_excluded,
        range_count=range_count,
        monthly_converted_count=monthly_count,
        hourly_converted_count=hourly_count,
        description_extracted_count=desc_count,
        disclosure_rate=disclosure_rate,
        min_salary=round(float(arr.min()), 2),
        p25_salary=round(float(p25), 2),
        median_salary=round(float(median), 2),
        p75_salary=round(float(p75), 2),
        max_salary=round(float(arr.max()), 2),
        confidence=conf,
        summary=summary,
    )
