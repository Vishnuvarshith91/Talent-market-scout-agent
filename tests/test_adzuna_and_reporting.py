"""Unit tests for Adzuna client, batch skill extraction (>200), and Markdown rendering."""

from __future__ import annotations

import pytest
import requests

from src.config.settings import Settings
from src.models.schemas import (
    CollectionSummary,
    DemandAnalysis,
    FinalReport,
    HiringRequest,
    RunNotes,
    SalaryAnalysis,
    SearchPlan,
    SkillsAnalysis,
)
from src.nodes.branches import analyse_skills
from src.analysis.outlook import build_deterministic_synthesis
from src.reporting.renderer import render_markdown_report
from src.tools.adzuna_client import AdzunaClient, AdzunaTransientError, resolve_country


def test_resolve_country_hints():
    assert resolve_country("Bangalore, India") == "in"
    assert resolve_country("bengalore", explicit_country="us", prefer_explicit=False) == "in"
    assert resolve_country("bengalore", explicit_country="gb", prefer_explicit=True) == "gb"
    assert resolve_country("London, Canada") == "ca"
    assert resolve_country("Fukuoka, Japan") != "gb"
    assert resolve_country("Austin, Texas") == "us"
    assert resolve_country("London, UK") == "gb"


def test_adzuna_client_pagination_and_normalization(monkeypatch):
    pages = {
        1: {
            "results": [
                {
                    "id": "101",
                    "title": "Data Analyst",
                    "company": {"display_name": "FinCorp"},
                    "location": {"display_name": "Bengaluru"},
                    "redirect_url": "https://adzuna.in/land/101",
                    "description": "SQL, Python, Power BI",
                    "salary_min": 1200000,
                    "salary_max": 1600000,
                    "salary_is_predicted": "0",
                }
            ]
        },
        2: {"results": []},
    }

    class FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.headers = {}
            self.text = ""

        def json(self):
            return self._payload

    def fake_get(url, params=None, timeout=20):
        page = int(url.rsplit("/", 1)[-1])
        return FakeResp(200, pages.get(page, {"results": []}))

    monkeypatch.setattr(requests, "get", fake_get)
    cfg = Settings(adzuna_app_id="id", adzuna_app_key="key")
    client = AdzunaClient(settings=cfg)
    postings = client.search("Data Analyst", "Bengaluru", country="in", max_results=10)
    assert len(postings) == 1
    assert postings[0].salary_currency == "INR"
    assert postings[0].salary_is_predicted is False


def test_adzuna_client_transient_timeout(monkeypatch):
    def always_timeout(url, params=None, timeout=20):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests, "get", always_timeout)
    cfg = Settings(adzuna_app_id="id", adzuna_app_key="key")
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = AdzunaClient(settings=cfg)
    with pytest.raises(AdzunaTransientError):
        client.search("Data Analyst", "Bengaluru", country="in", max_results=5)


def test_batched_skills_handles_over_200_postings():
    postings = [
        {
            "source": "adzuna",
            "source_id": str(i),
            "title": "Python Developer",
            "company": "Co",
            "location": "Bengaluru",
            "country": "in",
            "url": f"https://example.com/{i}",
            "description": "Python, SQL, Docker",
        }
        for i in range(215)
    ]
    res = analyse_skills({"cleaned_postings": postings}, use_llm=False)
    skl = SkillsAnalysis.model_validate(res["skills_result"])
    assert skl.status == "ok"
    assert skl.analysed_postings == 215
    assert skl.top_skills[0].count == 215


def test_markdown_renderer_mirrors_final_report():
    req = HiringRequest(role="Data Analyst", location="Bangalore", country="in")
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country="in")
    dem = DemandAnalysis(status="ok", total_postings=12, confidence="Medium", summary="12 postings found.")
    sal = SalaryAnalysis(status="ok", currency="INR", sample_size=6, disclosure_rate=0.5, p25_salary=800000, median_salary=1000000, p75_salary=1200000, confidence="Medium", summary="Median 1M INR.")
    skl = SkillsAnalysis(status="ok", analysed_postings=12, confidence="Medium", summary="SQL, Python.")
    syn = build_deterministic_synthesis(req, dem, sal, skl)
    report = FinalReport(
        request=req,
        search_plan=plan,
        collection=CollectionSummary(source="adzuna", retrieved_count=15, unique_relevant_count=12, retries=0, status="partial"),
        demand=dem,
        salary=sal,
        skills=skl,
        synthesis=syn,
        run_notes=RunNotes(raw_count=15, unique_count=12, collection_attempts=1),
    )
    md = render_markdown_report(report)
    assert f"`{syn.hiring_outlook}`" in md
    assert "₹10,00,000 (₹10.00 LPA)" in md
    assert "15 retrieved -> 12 unique relevant" in md

    # Partial report when demand branch failed must still use collection.unique_relevant_count (not 0!)
    failed_dem = DemandAnalysis(status="failed", error="Branch crash")
    partial_report = report.model_copy(update={"demand": failed_dem})
    partial_md = render_markdown_report(partial_report)
    assert "6/12" in partial_md
