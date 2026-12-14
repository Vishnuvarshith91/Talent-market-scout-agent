"""Unit tests for deduplication, demand, salary, skills, and hiring outlook rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.analysis.dedup import deduplicate_postings, filter_relevant_postings
from src.analysis.demand import compute_demand_analysis
from src.analysis.outlook import build_deterministic_synthesis, classify_hiring_outlook, validate_narrative
from src.analysis.salary import compute_salary_analysis
from src.analysis.skills import aggregate_skills
from src.models.schemas import DemandAnalysis, EmployerCount, HiringRequest, JobPosting, SalaryAnalysis, SkillsAnalysis


def _post(**kwargs) -> JobPosting:
    defaults = {
        "source": "adzuna",
        "source_id": "1",
        "title": "Python Developer",
        "company": "Acme Corp",
        "location": "Bengaluru",
        "country": "in",
        "url": "https://example.com/job/1",
        "description": "Python and SQL required.",
    }
    defaults.update(kwargs)
    return JobPosting(**defaults)


def test_deduplicate_by_id_url_and_composite():
    p1 = _post(source_id="10", url="https://example.com/j/10?utm_source=x")
    p2 = _post(source_id="10", url="https://other.com/j/99")  # duplicate source_id
    p3 = _post(source_id="11", url="https://example.com/j/10?utm_source=y")  # duplicate clean URL
    # Near-duplicate repost across boards with distinct ID/URL but same title+company+location
    p3_repost = _post(source_id="12", url="https://board2.com/j/999", location="Bengaluru")
    p4 = _post(source_id="", url="", title="Data Engineer!", company="Acme Corp", location="Bengaluru")
    p5 = _post(source_id="", url="", title="Data Engineer", company="acme corp", location="bengalore")
    res = deduplicate_postings([p1, p2, p3, p3_repost, p4, p5])
    assert len(res) == 2
    assert res[0].source_id == "10"
    assert res[1].title == "Data Engineer!"


def test_relevance_filtering_drops_off_topic():
    p_good = _post(source_id="1", title="Senior Python Developer", description="Django and FastAPI")
    p_bad = _post(source_id="2", title="Delivery Driver", description="Valid driving license required")
    kept, dropped = filter_relevant_postings([p_good, p_bad], ["Python Developer"])
    assert len(kept) == 1
    assert dropped == 1


def test_salary_calculations_and_exclusions():
    postings = [
        _post(source_id="1", salary_min=100000, salary_max=120000, salary_currency="USD", salary_period="annual"),
        _post(source_id="2", salary_min=10000, salary_max=None, salary_currency="USD", salary_period="monthly"),
        _post(source_id="3", salary_min=50, salary_max=60, salary_currency="USD", salary_period="hourly"),
        _post(source_id="4", salary_min=90000, salary_max=100000, salary_currency="USD", salary_is_predicted=True),
        _post(source_id="5", salary_min=80000, salary_max=90000, salary_currency="EUR", salary_period="annual"),
        _post(source_id="6", salary_min=None, salary_max=None, salary_currency=None),
    ]
    sal = compute_salary_analysis(postings, preferred_currency="USD")
    assert sal.currency == "USD"
    assert sal.sample_size == 3
    assert sal.predicted_excluded_count == 1
    assert sal.mixed_currency_excluded_count == 1
    assert sal.disclosure_rate == 0.5
    # Values: 110000, 120000, 55*2080=114400 -> median = 114400
    assert sal.median_salary == 114400.0
    assert sal.confidence == "Low"  # <5 samples


def test_inr_description_lpa_extraction_and_indian_formatting():
    from src.analysis.salary import format_currency

    assert format_currency(1525000, "INR") == "₹15,25,000 (₹15.25 LPA)"
    postings = [
        _post(source_id="1", country="in", description="Compensation: 12 - 18 LPA in Bangalore"),
        _post(source_id="2", country="in", description="Salary: ₹10,00,000 - ₹14,00,000"),
        _post(source_id="3", country="in", description="Great opportunity, competitive pay."),
    ]
    sal = compute_salary_analysis(postings, preferred_currency="INR")
    assert sal.currency == "INR"
    assert sal.sample_size == 2
    assert sal.median_salary == 1350000.0
    assert "₹13,50,000 (₹13.50 LPA)" in sal.summary

    # False-positive LPA guard: '10 lacs users' must NOT parse as salary
    non_sal = [_post(source_id="99", country="in", description="Serve over 10 lacs users daily.")]
    assert compute_salary_analysis(non_sal, preferred_currency="INR").sample_size == 0


def test_multi_currency_description_regex_and_hourly_daily_guards():
    postings = [
        _post(source_id="1", country="us", description="Compensation: $120k - $140k per year"),
        _post(source_id="2", country="us", description="Rate: $60/hr contract"),  # 60*2080 = 124,800
        _post(source_id="3", country="us", salary_min=450, salary_max=600, salary_currency="USD", salary_period="unknown"),  # daily rate ignored
    ]
    sal = compute_salary_analysis(postings, preferred_currency="USD")
    assert sal.sample_size == 2
    assert sal.hourly_converted_count == 1
    assert sal.median_salary == 127400.0


def test_skills_counted_once_per_posting_and_aliases_merged():
    postings = [
        _post(source_id="1", description="Postgres, PostgreSQL, POSTGRES and k8s and Python Python"),
        _post(source_id="2", description="Kubernetes and py with SQL"),
        _post(source_id="3", title="Operations Coordinator", description=""),
    ]
    skl = aggregate_skills(postings)
    counts = {s.skill: s for s in skl.top_skills}
    assert counts["PostgreSQL"].count == 1
    assert counts["Kubernetes"].count == 2
    assert counts["Python"].count == 2
    assert set(counts["PostgreSQL"].variants_seen) == {"postgres", "postgresql"}


def test_demand_and_outlook_labels():
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(days=2)).isoformat()
    old = (now - timedelta(days=25)).isoformat()

    # Favourable: <20 postings and <40% recent
    fav_posts = [_post(source_id=str(i), created=old, company=f"Co{i}") for i in range(10)]
    fav_dem = compute_demand_analysis(fav_posts, now=now)
    outlook_fav, _ = classify_hiring_outlook(
        fav_dem, SalaryAnalysis(), SkillsAnalysis()
    )
    assert outlook_fav == "Favourable"

    # Hard to fill: >=60 postings across >=4 employers with high recency
    hard_posts = [_post(source_id=str(i), created=recent, company=f"Co{i % 6}") for i in range(65)]
    hard_dem = compute_demand_analysis(hard_posts, now=now)
    outlook_hard, _ = classify_hiring_outlook(
        hard_dem, SalaryAnalysis(disclosure_rate=0.5), SkillsAnalysis()
    )
    assert outlook_hard == "Hard to fill"

    # Competitive + failed branch isolation in synthesis + unique_employers_count
    dem_comp = DemandAnalysis(
        status="ok",
        total_postings=25,
        recent_14d_count=12,
        unique_employers_count=12,
        top_employers=[EmployerCount(company="A", count=5)],
    )
    syn = build_deterministic_synthesis(
        HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        dem_comp,
        SalaryAnalysis(status="failed", error="Timeout"),
        SkillsAnalysis(status="ok", analysed_postings=25),
    )
    assert syn.hiring_outlook == "Competitive"
    assert "12 employers" in syn.outlook_reason
    assert any("Salary analysis unavailable" in i.finding for i in syn.insights)
    assert validate_narrative("Market looks Hard to fill today.", dem_comp, "Competitive") is None
    assert validate_narrative("Analysed 999 postings.", dem_comp, "Competitive") is None
