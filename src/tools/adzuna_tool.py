"""LangChain @tool wrapper around AdzunaClient."""

from __future__ import annotations

from typing import Optional
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config.settings import get_settings
from src.tools.adzuna_client import AdzunaClient, resolve_country


class AdzunaSearchInput(BaseModel):
    what: str = Field(..., description="Job title or search query keywords.")
    where: str = Field(..., description="City, state, or region name.")
    country: Optional[str] = Field(default=None, description="2-letter Adzuna country code (e.g. us, in, gb).")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Posting recency window in days.")
    max_results: int = Field(default=50, ge=1, le=200, description="Maximum postings to fetch for this query.")


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    what: str,
    where: str,
    country: str | None = None,
    max_days_old: int = 30,
    max_results: int = 50,
) -> list[dict]:
    """Search real job postings from the Adzuna API and return normalized posting dicts."""
    settings = get_settings()
    resolved_country = resolve_country(where, country)
    capped = min(max_results, settings.max_postings)
    client = AdzunaClient(settings=settings)
    postings = client.search(
        what=what,
        where=where,
        country=resolved_country,
        max_days_old=max_days_old,
        max_results=capped,
    )
    return [p.model_dump() for p in postings]
