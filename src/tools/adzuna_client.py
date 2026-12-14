"""Adzuna Jobs API client with pagination, safe rate-limit backoff, and normalization."""

from __future__ import annotations

import re
import time
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import requests

from src.config.settings import Settings, get_settings
from src.models.schemas import JobPosting

COUNTRY_CURRENCIES: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "br": "BRL",
    "za": "ZAR",
    "pl": "PLN",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "mx": "MXN",
}

# Checked FIRST with word boundaries so 'London, Canada' -> 'ca' and 'Fukuoka, Japan' != 'gb'.
COUNTRY_NAME_HINTS: dict[str, str] = {
    "india": "in",
    "united kingdom": "gb",
    "great britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "uk": "gb",
    "canada": "ca",
    "australia": "au",
    "germany": "de",
    "deutschland": "de",
    "france": "fr",
    "netherlands": "nl",
    "singapore": "sg",
    "new zealand": "nz",
    "brazil": "br",
    "brasil": "br",
    "south africa": "za",
    "poland": "pl",
    "spain": "es",
    "italy": "it",
    "austria": "at",
    "belgium": "be",
    "switzerland": "ch",
    "mexico": "mx",
    "united states": "us",
    "usa": "us",
}

CITY_REGION_HINTS: dict[str, str] = {
    "bengaluru": "in",
    "bengalore": "in",
    "bangalore": "in",
    "banglore": "in",
    "mumbai": "in",
    "bombay": "in",
    "delhi": "in",
    "new delhi": "in",
    "noida": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "edinburgh": "gb",
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    "ottawa": "ca",
    "sydney": "au",
    "melbourne": "au",
    "brisbane": "au",
    "berlin": "de",
    "munich": "de",
    "paris": "fr",
    "amsterdam": "nl",
    "auckland": "nz",
    "sao paulo": "br",
    "johannesburg": "za",
    "cape town": "za",
    "warsaw": "pl",
    "madrid": "es",
    "barcelona": "es",
    "milan": "it",
    "rome": "it",
    "vienna": "at",
    "brussels": "be",
    "zurich": "ch",
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "new york": "us",
    "nyc": "us",
    "california": "us",
    "san francisco": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
}

LOCATION_ALIASES: dict[str, str] = {
    "bengalore": "Bangalore",
    "banglore": "Bangalore",
    "bengaluru": "Bangalore",
    "bangalore": "Bangalore",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "gurgaon": "Gurugram",
    "nyc": "New York",
    "sf": "San Francisco",
    "bay area": "San Francisco",
}


class AdzunaTransientError(RuntimeError):
    """Retryable Adzuna transport or 5xx/429 error."""


class AdzunaClientError(RuntimeError):
    """Non-retryable Adzuna auth or configuration error."""


def normalize_location_name(location: str) -> str:
    """Normalize whitespace and unify common city spelling variants."""
    cleaned = re.sub(r"\s+", " ", location.strip())
    if not cleaned:
        return ""
    parts = [p.strip() for p in cleaned.split(",")]
    normed = [LOCATION_ALIASES.get(p.lower(), p) for p in parts if p]
    return ", ".join(normed)


def _match_word_boundary(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase)}\b", text))


def resolve_country(
    location: str,
    explicit_country: str | None = None,
    prefer_explicit: bool = False,
) -> str:
    """Resolve Adzuna 2-letter country code with word boundaries and country-first priority."""
    exp = explicit_country.strip().lower() if explicit_country else ""
    if prefer_explicit and exp in COUNTRY_CURRENCIES:
        return exp

    loc_lower = location.lower()
    for hint, code in COUNTRY_NAME_HINTS.items():
        if _match_word_boundary(loc_lower, hint):
            return code
    for hint, code in CITY_REGION_HINTS.items():
        if _match_word_boundary(loc_lower, hint):
            return code
    if exp in COUNTRY_CURRENCIES:
        return exp
    return "us"


def default_currency_for_country(country: str) -> str:
    return COUNTRY_CURRENCIES.get(country.lower(), "USD")


def _infer_adzuna_period(s_min: float | None, s_max: float | None, country: str) -> str:
    """Guard against hourly/daily contract rates masquerading as annual Adzuna salaries."""
    vals = [v for v in (s_min, s_max) if v is not None and v > 0]
    if not vals:
        return "unknown"
    hi = max(vals)
    if hi <= 250:
        return "hourly"
    annual_floor = 50_000 if country.lower() == "in" else 12_000
    if hi < annual_floor:
        return "unknown"
    return "annual"


def normalize_adzuna_record(raw: dict[str, Any], country: str) -> JobPosting:
    """Convert one raw Adzuna JSON item into a typed JobPosting."""
    company_obj = raw.get("company") or {}
    loc_obj = raw.get("location") or {}
    s_min_raw = raw.get("salary_min")
    s_max_raw = raw.get("salary_max")
    s_min = float(s_min_raw) if s_min_raw is not None else None
    s_max = float(s_max_raw) if s_max_raw is not None else None
    predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    currency = default_currency_for_country(country)
    period = _infer_adzuna_period(s_min, s_max, country)

    raw_salary = ""
    if s_min is not None or s_max is not None:
        raw_salary = f"{currency} {s_min or ''}-{s_max or ''} ({period})"
        if predicted:
            raw_salary += " [predicted]"

    return JobPosting(
        source="adzuna",
        source_id=str(raw.get("id") or ""),
        title=str(raw.get("title") or "").strip() or "Untitled Role",
        company=str(company_obj.get("display_name") or "Unknown").strip(),
        location=normalize_location_name(str(loc_obj.get("display_name") or "")),
        country=country.lower(),
        url=str(raw.get("redirect_url") or "").strip(),
        description=str(raw.get("description") or "").strip(),
        created=raw.get("created"),
        salary_min=s_min,
        salary_max=s_max,
        salary_currency=currency if (s_min is not None or s_max is not None) else None,
        salary_period=period if period in {"annual", "monthly", "hourly", "unknown"} else "unknown",
        salary_is_predicted=predicted,
        raw_salary_text=raw_salary,
    )


def parse_retry_after(header_val: str | None, default: float = 2.0, max_wait: float = 5.0) -> float:
    """Safely parse integer seconds or HTTP-date Retry-After header."""
    if not header_val:
        return default
    raw = header_val.strip()
    if raw.isdigit():
        return min(max(float(raw), 0.1), max_wait)
    try:
        dt = parsedate_to_datetime(raw)
        delta = dt.timestamp() - time.time()
        return min(max(delta, 0.1), max_wait)
    except Exception:  # noqa: BLE001
        return default


class AdzunaClient:
    """Thin HTTP client for Adzuna job search API."""

    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    def __init__(self, settings: Settings | None = None, timeout: int = 20, max_attempts: int = 3) -> None:
        self.settings = settings or get_settings()
        self.timeout = timeout
        self.max_attempts = max_attempts

    def _fetch_page(self, country: str, page: int, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.BASE_URL}/{country.lower()}/search/{page}"
        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                resp = requests.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_err = AdzunaTransientError(f"Adzuna request error: {exc}")
                if attempt + 1 < self.max_attempts:
                    time.sleep(min(2**attempt, 4))
                continue

            if resp.status_code == 429:
                last_err = AdzunaTransientError("Adzuna rate limit (429)")
                if attempt + 1 < self.max_attempts:
                    time.sleep(parse_retry_after(resp.headers.get("Retry-After")))
                continue
            if resp.status_code >= 500:
                last_err = AdzunaTransientError(f"Adzuna server error ({resp.status_code})")
                if attempt + 1 < self.max_attempts:
                    time.sleep(min(2**attempt, 4))
                continue
            if resp.status_code >= 400:
                raise AdzunaClientError(f"Adzuna client error {resp.status_code}: {resp.text[:200]}")
            return resp.json()

        raise last_err or AdzunaTransientError("Adzuna transient failure")

    def search(
        self,
        what: str,
        where: str,
        country: str = "us",
        max_days_old: int = 30,
        max_results: int = 50,
    ) -> list[JobPosting]:
        """Search Adzuna across pages up to max_results."""
        self.settings.validate_adzuna()
        country = country.lower()
        per_page = min(50, max_results)
        collected: list[JobPosting] = []
        page = 1

        effective_what = what.strip()
        where_clean = where.strip()
        if where_clean.lower() in {"remote", "anywhere"} and "remote" not in effective_what.lower():
            effective_what = f"{effective_what} remote".strip()

        while len(collected) < max_results:
            params: dict[str, Any] = {
                "app_id": self.settings.adzuna_app_id,
                "app_key": self.settings.adzuna_app_key,
                "results_per_page": per_page,
                "what": effective_what,
                "max_days_old": max_days_old,
                "content-type": "application/json",
            }
            if where_clean and where_clean.lower() not in {"remote", "anywhere", "unspecified location"}:
                params["where"] = where_clean

            payload = self._fetch_page(country, page, params)
            results = payload.get("results") or []
            if not results:
                break
            for item in results:
                collected.append(normalize_adzuna_record(item, country))
                if len(collected) >= max_results:
                    break
            if len(results) < per_page:
                break
            page += 1
        return collected


def clean_url_key(url: str) -> str:
    """Strip query/fragment from URL for conservative duplicate matching."""
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.netloc}{parsed.path}".lower().rstrip("/")
