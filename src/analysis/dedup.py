"""Deterministic deduplication and relevance filtering for JobPostings."""

from __future__ import annotations

import re
from src.models.schemas import JobPosting
from src.tools.adzuna_client import clean_url_key, normalize_location_name

_STOPWORDS = {
    "a", "an", "and", "the", "of", "for", "in", "at", "with",
    "senior", "junior", "mid", "level", "lead", "staff", "principal",
    "remote", "hybrid", "onsite", "i", "ii", "iii",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _role_tokens(title_variants: list[str]) -> set[str]:
    tokens: set[str] = set()
    for t in title_variants:
        for word in _norm(t).split():
            if len(word) >= 2 and word not in _STOPWORDS:
                tokens.add(word)
    return tokens


def filter_relevant_postings(
    postings: list[JobPosting],
    title_variants: list[str],
) -> tuple[list[JobPosting], int]:
    """Keep postings matching core role keywords in title or snippet; return (kept, dropped)."""
    keywords = _role_tokens(title_variants)
    if not keywords:
        return postings, 0

    kept: list[JobPosting] = []
    dropped = 0
    for p in postings:
        haystack = _norm(f"{p.title} {p.description[:300]}")
        words = set(haystack.split())
        if words & keywords or any(k in haystack for k in keywords if len(k) >= 4):
            kept.append(p)
        else:
            dropped += 1
    return kept, dropped


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate across source_id, clean URL, AND composite (title, company, location) reposts."""
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for p in postings:
        if p.source_id:
            sid = f"{p.source}:{p.source_id}"
            if sid in seen_ids:
                continue
        url_key = clean_url_key(p.url)
        if url_key and url_key in seen_urls:
            continue

        norm_comp = _norm(p.company)
        norm_loc = _norm(normalize_location_name(p.location))
        comp_key = (_norm(p.title), norm_comp, norm_loc)
        has_named_company = bool(norm_comp and norm_comp != "unknown")
        if (has_named_company or (not p.source_id and not url_key)) and comp_key in seen_keys:
            continue

        if p.source_id:
            seen_ids.add(f"{p.source}:{p.source_id}")
        if url_key:
            seen_urls.add(url_key)
        if has_named_company or (not p.source_id and not url_key):
            seen_keys.add(comp_key)
        unique.append(p)

    return unique
