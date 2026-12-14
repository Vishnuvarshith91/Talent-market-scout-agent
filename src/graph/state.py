"""Typed LangGraph state schema with parallel-safe reducers."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    thread_id: str
    raw_input: str
    requested_date_days: int
    requested_target_postings: int

    hiring_request: dict[str, Any]
    is_ambiguous: bool
    clarification_questions: list[str]
    clarification_answers: list[str]
    clarification_completed: bool

    search_plan: dict[str, Any]
    plan_approved: bool

    collection_attempts: int
    search_queries_used: list[str]
    executed_query_keys: list[str]
    raw_retrieved_count: int
    irrelevant_dropped_count: int
    raw_postings: list[dict[str, Any]]
    cleaned_postings: list[dict[str, Any]]
    collection_status: str

    demand_result: dict[str, Any]
    salary_result: dict[str, Any]
    skills_result: dict[str, Any]

    market_synthesis: dict[str, Any]
    final_report: dict[str, Any]
    report_markdown: str

    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
    limitations: Annotated[list[str], operator.add]
