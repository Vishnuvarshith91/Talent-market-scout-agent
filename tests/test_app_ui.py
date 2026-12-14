"""Headless Streamlit UI, clarification flow, provider error, and CLI runner tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import run_cli
import src.nodes.collection as collection_mod
from tests.test_graph_flow import _make_fake_llm, _mock_postings

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders_status_and_toggleable_workflow():
    fake_status = {
        "ok": True,
        "provider": "ollama",
        "model": "qwen3:4b",
        "detail": "Ready",
        "latency_ms": 12,
    }
    with patch("src.services.llm_factory.check_llm_status", return_value=fake_status):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        assert len(at.echarts_chart) == 1
        assert len(at.echarts_chart[0].spec["series"][0]["data"]) == 11
        at.toggle(key="show_graph_viz").set_value(False).run()
        assert not at.exception
        assert len(at.echarts_chart) == 0


def test_app_streaming_submit_and_plan_approval_no_duplicate_keys(monkeypatch):
    fake_status = {"ok": True, "provider": "ollama", "model": "qwen3:4b", "detail": "Ready", "latency_ms": 5}
    observed_calls = []

    class FakeTool:
        def invoke(self, args):
            observed_calls.append(dict(args))
            return _mock_postings(args.get("max_results", 50))

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())

    with (
        patch("src.services.llm_factory.check_llm_status", return_value=fake_status),
        patch("src.services.llm_factory.get_chat_model", return_value=_make_fake_llm(ambiguous=False)),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        assert not at.exception

        at.form("request_form").text_input[0].set_value("Data Analyst, Bangalore")
        at.number_input(key="req_days").set_value(60)
        at.number_input(key="req_target").set_value(100)
        at.form("request_form").form_submit_button[0].click().run()
        assert not at.exception
        assert len(at.echarts_chart) == 1

        # Lookback days & target postings are entered once in request_form and preserved without duplicating inputs in plan_form
        tid = at.session_state["thread_id"]
        assert all(w.key not in {f"plan_days_{tid}", f"plan_target_{tid}"} for w in at.number_input)
        at.form("plan_form").form_submit_button[0].click().run()
        assert not at.exception
        assert observed_calls[-1]["max_days_old"] == 60
        assert observed_calls[-1]["max_results"] == 100
        assert at.metric[0].value == "100"


def test_app_clarification_form_and_provider_error_banner(monkeypatch):
    fake_status = {"ok": True, "provider": "ollama", "model": "qwen3:4b", "detail": "Ready", "latency_ms": 5}

    class FakeTool:
        def invoke(self, args):
            return _mock_postings(16)

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())

    with (
        patch("src.services.llm_factory.check_llm_status", return_value=fake_status),
        patch("src.services.llm_factory.get_chat_model", return_value=_make_fake_llm(ambiguous=True)),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.form("request_form").text_input[0].set_value("Engineer, Texas")
        at.form("request_form").form_submit_button[0].click().run()
        assert not at.exception
        # Clarification form rendered
        at.form("clarify_form").text_input[0].set_value("Backend Software")
        at.form("clarify_form").text_input[1].set_value("Austin")
        at.form("clarify_form").form_submit_button[0].click().run()
        assert not at.exception
        assert at.form("plan_form")

    # Provider failure renders st.error instead of crashing
    with (
        patch("src.services.llm_factory.check_llm_status", return_value=fake_status),
        patch("src.services.llm_factory.get_chat_model", side_effect=RuntimeError("Ollama unreachable")),
    ):
        at_err = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at_err.form("request_form").text_input[0].set_value("Data Analyst, Bangalore")
        at_err.form("request_form").form_submit_button[0].click().run()
        assert not at_err.exception
        assert any("Ollama unreachable" in e.value for e in at_err.error)


def test_run_cli_exports_sample(tmp_path, monkeypatch):
    class FakeTool:
        def invoke(self, args):
            return _mock_postings(16)

    monkeypatch.setattr(collection_mod, "search_adzuna_jobs", FakeTool())
    monkeypatch.chdir(tmp_path)
    with patch("src.graph.builder.build_graph", wraps=run_cli.build_graph) as _:
        from langgraph.checkpoint.memory import MemorySaver

        fake_graph = run_cli.build_graph(
            llm=_make_fake_llm(ambiguous=False),
            checkpointer=MemorySaver(),
            use_llm_branches=False,
        )
        with patch("run_cli.build_graph", return_value=fake_graph):
            res = run_cli.run_interactive("Data Analyst, Bangalore", save_sample="demo_run", auto_approve=True)
            assert res["final_report"]["demand"]["total_postings"] == 16
            assert (tmp_path / "samples" / "demo_run" / "brief.json").exists()
            assert (tmp_path / "samples" / "demo_run" / "brief.md").exists()
            qa = json.loads((tmp_path / "samples" / "demo_run" / "clarification_qa.json").read_text(encoding="utf-8"))
            assert qa["query"] == "Data Analyst, Bangalore"
