"""End-to-end LangGraph tests for routing, interrupt/resume, broadening cap, and fault isolation."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from src.graph.builder import build_graph
from src.models.schemas import FinalReport, RequestAnalysis, SearchPlan
import src.nodes.branches as branches_mod
import src.nodes.collection as collection_mod


class _FakeStructuredWrapper:
    def __init__(self, schema: type[BaseModel], responder):
        self.schema = schema
        self.responder = responder

    def invoke(self, messages, **kwargs):
        return self.responder(self.schema, messages)


class FakeChatModel(BaseChatModel):
    """Lightweight deterministic chat model stub supporting structured output & tool binding."""

    responder: object
    tool_calls_to_emit: list[dict] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = AIMessage(content="", tool_calls=self.tool_calls_to_emit)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return _FakeStructuredWrapper(schema, self.responder)


def _make_fake_llm(ambiguous: bool = False):
    def responder(schema, messages):
        text = "\n".join(getattr(m, "content", "") for m in messages)
        if schema is RequestAnalysis:
            if ambiguous and "Clarifications:" not in text:
                return RequestAnalysis(
                    role="Engineer",
                    location="Texas",
                    country="us",
                    is_ambiguous=True,
                    clarifying_questions=["Which engineering discipline?", "Which city in Texas?"],
                )
            return RequestAnalysis(
                role="Backend Software Engineer" if "Clarifications:" in text else "Data Analyst",
                location="Austin, Texas" if "Clarifications:" in text else "Bangalore",
                country="us" if "Clarifications:" in text else "in",
                is_ambiguous=False,
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Analyst"],
                location="Bangalore",
                country="in",
                date_days=30,
                target_postings=50,
            )
        return schema.model_validate({})

    return FakeChatModel(
        responder=responder,
        tool_calls_to_emit=[
            {
                "id": "call_1",
                "name": "search_adzuna_jobs",
                "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_results": 20},
            }
        ],
    )


def _mock_postings(count: int):
    return [
        {
            "source": "adzuna",
            "source_id": str(i),
            "title": "Data Analyst",
            "company": f"Company {i}",
            "location": "Bangalore",
            "country": "in",
            "url": f"https://example.com/{i}",
            "description": "Python SQL Tableau",
            "salary_min": 900000 + i * 10000,
            "salary_max": 1100000 + i * 10000,
            "salary_currency": "INR",
            "salary_period": "annual",
            "salary_is_predicted": False,
        }
        for i in range(count)
    ]


def test_clear_request_skips_clarification_and_blocks_before_approval(monkeypatch):
    calls = []

    class FakeTool:
        def invoke(self, args):
            calls.append(args)
            return _mock_postings(20)

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())

    graph = build_graph(llm=_make_fake_llm(ambiguous=False), checkpointer=MemorySaver(), use_llm_branches=False)
    cfg = {"configurable": {"thread_id": "t-clear"}}

    paused = graph.invoke({"thread_id": "t-clear", "raw_input": "Data Analyst, Bangalore"}, config=cfg)
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"
    assert len(calls) == 0  # No API collection before approval

    final = graph.invoke(Command(resume={"approved": True}), config=cfg)
    assert len(calls) == 1
    report = FinalReport.model_validate(final["final_report"])
    assert report.demand.total_postings == 20
    assert report.run_notes.clarification_questions == []


def test_ambiguous_request_interrupts_resumes_and_caps_broadening(monkeypatch):
    calls = []

    class FakeTool:
        def invoke(self, args):
            calls.append(args)
            # Only 3 postings -> insufficient (<15), triggers max 2 broadening retries (3 total calls)
            return _mock_postings(3)

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())

    graph = build_graph(llm=_make_fake_llm(ambiguous=True), checkpointer=MemorySaver(), use_llm_branches=False)
    cfg = {"configurable": {"thread_id": "t-ambig"}}

    step1 = graph.invoke({"thread_id": "t-ambig", "raw_input": "Engineer, Texas"}, config=cfg)
    assert step1["__interrupt__"][0].value["type"] == "clarification"

    step2 = graph.invoke(Command(resume=["Backend Software", "Austin"]), config=cfg)
    assert step2["__interrupt__"][0].value["type"] == "plan_approval"

    final = graph.invoke(
        Command(resume={"approved": True, "search_plan": {"location": "Austin, Texas", "country": "us"}}),
        config=cfg,
    )
    report = FinalReport.model_validate(final["final_report"])
    assert report.run_notes.collection_attempts == 3  # 1 initial + 2 broadening retries max
    assert report.collection.retries == 2
    assert any(c["max_days_old"] == 45 for c in calls)
    assert any(c["max_days_old"] == 60 and c["where"] == "Texas" for c in calls)
    assert any("Sample size is small" in lim for lim in report.run_notes.limitations)


def test_parallel_branch_failure_isolation(monkeypatch):
    class FakeTool:
        def invoke(self, args):
            return _mock_postings(18)

    def boom(*args, **kwargs):
        raise ValueError("Simulated salary failure")

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())
    monkeypatch.setattr(branches_mod, "compute_salary_analysis", boom)

    graph = build_graph(llm=_make_fake_llm(ambiguous=False), checkpointer=MemorySaver(), use_llm_branches=False)
    cfg = {"configurable": {"thread_id": "t-fail"}}

    graph.invoke({"thread_id": "t-fail", "raw_input": "Data Analyst, Bangalore"}, config=cfg)
    final = graph.invoke(Command(resume={"approved": True}), config=cfg)

    report = FinalReport.model_validate(final["final_report"])
    assert report.demand.status == "ok"
    assert report.skills.status == "ok"
    assert report.salary.status == "failed"
    assert "Simulated salary failure" in (report.salary.error or "")


def test_vague_clarification_answers_and_conflicting_request(monkeypatch):
    class FakeTool:
        def invoke(self, args):
            return _mock_postings(5)

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())
    graph = build_graph(llm=_make_fake_llm(ambiguous=True), checkpointer=MemorySaver(), use_llm_branches=False)
    cfg = {"configurable": {"thread_id": "t-vague"}}

    # Ambiguous / conflicting request triggers clarification
    step1 = graph.invoke({"thread_id": "t-vague", "raw_input": "Remote onsite engineer"}, config=cfg)
    assert step1["__interrupt__"][0].value["type"] == "clarification"

    # Vague answers still advance cleanly with explicit limitation logged
    step2 = graph.invoke(Command(resume=["idk", ""]), config=cfg)
    assert step2["__interrupt__"][0].value["type"] == "plan_approval"
    assert any("unresolved" in lim.lower() for lim in step2.get("limitations", []))


def test_plan_malformed_edit_and_clean_abort(monkeypatch):
    graph = build_graph(llm=_make_fake_llm(ambiguous=False), checkpointer=MemorySaver(), use_llm_branches=False)
    cfg = {"configurable": {"thread_id": "t-abort"}}

    graph.invoke({"thread_id": "t-abort", "raw_input": "Data Analyst, Bangalore"}, config=cfg)
    # Malformed edit (empty title_variants) re-prompts safely instead of crashing
    re_prompt = graph.invoke(Command(resume={"approved": True, "search_plan": {"title_variants": []}}), config=cfg)
    assert re_prompt["__interrupt__"][0].value["type"] == "plan_approval"

    # Clean abort exits to generate_report without calling Adzuna
    aborted = graph.invoke(Command(resume={"approved": False, "abort": True}), config=cfg)
    report = FinalReport.model_validate(aborted["final_report"])
    assert report.collection.status == "skipped"
    assert any("aborted" in e.lower() for e in report.run_notes.errors)


def test_hallucinated_work_mode_stripped_and_broad_location_replaced():
    def responder(schema, messages):
        human_text = getattr(messages[-1], "content", "")
        if schema is RequestAnalysis and "Clarifications:" not in human_text:
            if "Engineer, Texas" in human_text:
                return RequestAnalysis(
                    role="Engineer",
                    location="Texas",
                    country="us",
                    work_mode="remote",  # Hallucinated: user did not ask for remote
                    is_ambiguous=True,
                    clarifying_questions=["Which engineering discipline?", "Entire Texas or a specific city?"],
                )
            return RequestAnalysis(
                role="Data Analyst",
                location="Bangalore",
                country="in",
                work_mode="remote",  # Hallucinated
                is_ambiguous=False,
            )
        if schema is RequestAnalysis and "Clarifications:" in human_text:
            # Simulates small model forgetting to replace broad 'Texas' with 'Dallas'
            return RequestAnalysis(role="python developer", location="Texas", country="us", work_mode="remote")
        if schema is SearchPlan:
            if "Dallas" in human_text:
                return SearchPlan(
                    title_variants=["Python Developer"],
                    location="Dallas",
                    country="us",
                    work_mode="remote",  # Hallucinated by planner
                )
            return SearchPlan(
                title_variants=["Data Analyst"],
                location="Bangalore",
                country="in",
                work_mode="remote",  # Hallucinated by planner
            )
        return schema.model_validate({})

    llm = FakeChatModel(responder=responder)
    graph = build_graph(llm=llm, checkpointer=MemorySaver(), use_llm_branches=False)

    # Clear request: hallucinated work_mode='remote' must be stripped in both request & plan
    paused = graph.invoke(
        {"thread_id": "t-no-wm", "raw_input": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "t-no-wm"}},
    )
    plan = paused["__interrupt__"][0].value["search_plan"]
    assert plan["work_mode"] is None

    # Ambiguous request: clarification answer 'Dallas' replaces broad 'Texas'
    g2 = build_graph(llm=llm, checkpointer=MemorySaver(), use_llm_branches=False)
    cfg2 = {"configurable": {"thread_id": "t-dallas"}}
    g2.invoke({"thread_id": "t-dallas", "raw_input": "Engineer, Texas"}, config=cfg2)
    step2 = g2.invoke(Command(resume=["python developer", "Dallas"]), config=cfg2)
    assert step2["__interrupt__"][0].value["search_plan"]["location"] == "Dallas"
    assert step2["__interrupt__"][0].value["search_plan"]["work_mode"] is None
