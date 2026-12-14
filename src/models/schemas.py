"""Pydantic schemas for Talent Market Scout Agent."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
BranchStatus = Literal["ok", "failed", "skipped"]


class HiringRequest(BaseModel):
    """Normalized hiring request supplied by the user."""

    raw_input: str = ""
    role: str = Field(..., min_length=1)
    location: str = Field(default="")
    country: str = Field(default="us", min_length=2, max_length=2)
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    currency: Optional[str] = None


class RequestAnalysis(BaseModel):
    """LLM output for request parsing and ambiguity detection."""

    role: str = ""
    location: str = ""
    country: Optional[str] = None
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    currency: Optional[str] = None
    is_ambiguous: bool = False
    ambiguity_reason: str = ""
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    """Approved or proposed job search plan."""

    title_variants: list[str] = Field(..., min_length=1)
    location: str = Field(default="")
    country: str = Field(default="us", min_length=2, max_length=2)
    date_days: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=50, ge=10, le=500)
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    notes: str = ""


class JobPosting(BaseModel):
    """Normalized job posting record from a jobs API."""

    source: str = "adzuna"
    source_id: str = ""
    title: str
    company: str = "Unknown"
    location: str = ""
    country: str = "us"
    url: str = ""
    description: str = ""
    created: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[Literal["annual", "monthly", "hourly", "unknown"]] = "annual"
    salary_is_predicted: bool = False
    raw_salary_text: str = ""


class EmployerCount(BaseModel):
    company: str
    count: int


class DemandAnalysis(BaseModel):
    status: BranchStatus = "ok"
    total_postings: int = 0
    recent_7d_count: int = 0
    recent_14d_count: int = 0
    unique_employers_count: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    confidence: ConfidenceLevel = "Low"
    summary: str = ""
    error: Optional[str] = None


class SalaryAnalysis(BaseModel):
    status: BranchStatus = "ok"
    currency: Optional[str] = None
    sample_size: int = 0
    predicted_excluded_count: int = 0
    mixed_currency_excluded_count: int = 0
    range_count: int = 0
    monthly_converted_count: int = 0
    hourly_converted_count: int = 0
    description_extracted_count: int = 0
    disclosure_rate: float = 0.0
    min_salary: Optional[float] = None
    p25_salary: Optional[float] = None
    median_salary: Optional[float] = None
    p75_salary: Optional[float] = None
    max_salary: Optional[float] = None
    confidence: ConfidenceLevel = "Low"
    summary: str = ""
    error: Optional[str] = None


class SkillCount(BaseModel):
    skill: str
    count: int
    percentage: float
    variants_seen: list[str] = Field(default_factory=list)


class SkillsAnalysis(BaseModel):
    status: BranchStatus = "ok"
    analysed_postings: int = 0
    top_skills: list[SkillCount] = Field(default_factory=list)
    confidence: ConfidenceLevel = "Low"
    summary: str = ""
    error: Optional[str] = None


class InsightItem(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "general"]
    finding: str
    evidence_count: int = 0
    confidence: ConfidenceLevel = "Low"


class MarketSynthesis(BaseModel):
    hiring_outlook: HiringOutlookLabel
    outlook_reason: str
    executive_summary: str
    suggested_title: str
    suggested_salary_band: str
    priority_skills: list[str] = Field(default_factory=list)
    insights: list[InsightItem] = Field(default_factory=list)


class CollectionSummary(BaseModel):
    source: str = "adzuna"
    retrieved_count: int = 0
    unique_relevant_count: int = 0
    irrelevant_dropped_count: int = 0
    retries: int = 0
    status: str = "unknown"


class RunNotes(BaseModel):
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_answers: list[str] = Field(default_factory=list)
    search_queries_used: list[str] = Field(default_factory=list)
    collection_attempts: int = 0
    raw_count: int = 0
    unique_count: int = 0
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    request: HiringRequest
    search_plan: SearchPlan
    collection: CollectionSummary
    demand: DemandAnalysis
    salary: SalaryAnalysis
    skills: SkillsAnalysis
    synthesis: MarketSynthesis
    run_notes: RunNotes
