"""Streamlit UI for Talent Market Scout Agent with error handling, provider keys, and live right-side graph."""

from __future__ import annotations

import json
import time
import uuid

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.analysis.salary import format_currency
from src.config.settings import Settings, get_settings
from src.graph.builder import build_graph
from src.graph.visualizer import build_workflow_echarts_option
from src.models.schemas import FinalReport
from src.services.llm_factory import check_llm_status, get_chat_model

NODE_LABELS: dict[str, str] = {
    "understand_request": "Understanding hiring request",
    "clarify_request": "Applying user clarifications",
    "create_search_plan": "Drafting search plan",
    "approve_search_plan": "Waiting for plan approval",
    "collect_jobs": "Collecting & deduplicating Adzuna jobs",
    "broaden_search": "Broadening search parameters",
    "analyse_demand": "Analysing market demand",
    "analyse_salary": "Analysing disclosed compensation",
    "analyse_skills": "Analysing requested skills",
    "synthesise_market": "Synthesising hiring outlook",
    "generate_report": "Generating JSON & Markdown report",
}

st.set_page_config(
    page_title="Talent market scout agent",
    page_icon=":material/travel_explore:",
    layout="wide",
)


def _init_session(base_cfg: Settings) -> None:
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = MemorySaver()
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "result" not in st.session_state:
        st.session_state.result = {}
    if "active_node_id" not in st.session_state:
        st.session_state.active_node_id = None
    if "completed_nodes" not in st.session_state:
        st.session_state.completed_nodes = []
    if "run_state" not in st.session_state:
        st.session_state.run_state = "idle"
    if "last_duration_s" not in st.session_state:
        st.session_state.last_duration_s = None
    if "last_error" not in st.session_state:
        st.session_state.last_error = ""
    if "selected_provider" not in st.session_state:
        st.session_state.selected_provider = base_cfg.llm_provider
    if "ollama_model_input" not in st.session_state:
        st.session_state.ollama_model_input = base_cfg.ollama_model
    if "openrouter_model_input" not in st.session_state:
        st.session_state.openrouter_model_input = base_cfg.openrouter_model


@st.cache_data(ttl=15, show_spinner=False)
def _cached_llm_status(provider: str, ollama_model: str, openrouter_model: str) -> dict:
    base = get_settings()
    cfg = base.model_copy(
        update={
            "llm_provider": provider,
            "ollama_model": ollama_model,
            "openrouter_model": openrouter_model,
        }
    )
    return check_llm_status(cfg)


def _active_settings() -> Settings:
    base = get_settings()
    provider = st.session_state.get("selected_provider", base.llm_provider)
    return base.model_copy(
        update={
            "llm_provider": provider,
            "ollama_model": st.session_state.get("ollama_model_input") or base.ollama_model,
            "openrouter_model": st.session_state.get("openrouter_model_input") or base.openrouter_model,
        }
    )


def _render_right_viz(viz_slot) -> None:
    if viz_slot is None:
        return
    option = build_workflow_echarts_option(
        completed_nodes=st.session_state.completed_nodes,
        active_node_id=st.session_state.active_node_id,
        run_state=st.session_state.run_state,
        state=st.session_state.result,
    )
    viz_slot.echarts_chart(
        option,
        height=580,
        alt="Interactive LangGraph workflow showing node states, parallel branches, and live hover details",
    )


def _stream_graph(payload: dict | Command, status_box, badge_slot, viz_slot) -> bool:
    """Stream LangGraph node updates safely; returns True on success/pause, False on error."""
    t0 = time.perf_counter()
    st.session_state.run_state = "running"
    st.session_state.last_error = ""
    if isinstance(payload, dict):
        st.session_state.completed_nodes = []
        st.session_state.result = {}

    try:
        cfg = _active_settings()
        llm = get_chat_model(cfg)
        graph = build_graph(llm=llm, checkpointer=st.session_state.checkpointer)
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        with status_box.status("Running agent workflow...", expanded=True) as status:
            for chunk in graph.stream(payload, config=config, stream_mode="updates"):
                for node_name, update_val in chunk.items():
                    if node_name == "__interrupt__":
                        st.session_state.run_state = "paused"
                        st.session_state.active_node_id = None
                        badge_slot.badge("Paused: input needed", icon=":material/pause_circle:", color="orange")
                        status.update(label="Paused for human review", state="complete", expanded=False)
                    else:
                        label = NODE_LABELS.get(node_name, node_name)
                        st.session_state.active_node_id = node_name
                        if node_name not in st.session_state.completed_nodes:
                            st.session_state.completed_nodes.append(node_name)
                        if isinstance(update_val, dict):
                            st.session_state.result = {**st.session_state.result, **update_val}
                        badge_slot.badge(f"Running: {node_name}", icon=":material/sync:", color="blue")
                        status.write(f":material/check_circle: {label} ({time.perf_counter() - t0:.1f}s)")
                        _render_right_viz(viz_slot)

            snapshot = graph.get_state(config)
            state_vals = dict(snapshot.values or {})
            if snapshot.tasks and any(getattr(t, "interrupts", None) for t in snapshot.tasks):
                interrupt_list = [intr for t in snapshot.tasks for intr in getattr(t, "interrupts", ())]
                state_vals["__interrupt__"] = interrupt_list
                st.session_state.run_state = "paused"
                status.update(label="Waiting for human checkpoint", state="complete", expanded=False)
            else:
                st.session_state.run_state = "complete"
                st.session_state.active_node_id = None
                status.update(label=f"Completed in {time.perf_counter() - t0:.1f}s", state="complete", expanded=False)

            st.session_state.last_duration_s = round(time.perf_counter() - t0, 1)
            st.session_state.result = state_vals
            _render_right_viz(viz_slot)
        return True
    except Exception as exc:  # noqa: BLE001
        st.session_state.run_state = "failed"
        st.session_state.last_error = str(exc)
        st.session_state.last_duration_s = round(time.perf_counter() - t0, 1)
        badge_slot.badge("Run failed", icon=":material/error:", color="red")
        status_box.error(f"Execution failed: {exc}", icon=":material/error:")
        _render_right_viz(viz_slot)
        return False


base_cfg = get_settings()
_init_session(base_cfg)

# Sidebar: controls, separate per-provider model keys, LLM health check, visualization hide-out
with st.sidebar:
    st.header("Controls", icon=":material/tune:")
    if st.button("Start new session", icon=":material/restart_alt:", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.result = {}
        st.session_state.completed_nodes = []
        st.session_state.active_node_id = None
        st.session_state.run_state = "idle"
        st.session_state.last_duration_s = None
        st.session_state.last_error = ""
        st.rerun()

    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")

    provider = st.segmented_control(
        "LLM provider",
        options=["ollama", "openrouter"],
        default=st.session_state.selected_provider,
        key="provider_picker",
    )
    if provider and provider != st.session_state.selected_provider:
        st.session_state.selected_provider = provider

    if st.session_state.selected_provider == "ollama":
        st.text_input("Ollama model", key="ollama_model_input", help="Local Ollama model tag.")
    else:
        st.text_input("OpenRouter model", key="openrouter_model_input", help="OpenRouter model slug.")

    llm_health = _cached_llm_status(
        st.session_state.selected_provider,
        st.session_state.ollama_model_input,
        st.session_state.openrouter_model_input,
    )
    if llm_health["ok"]:
        lat = f" ({llm_health['latency_ms']} ms)" if llm_health.get("latency_ms") is not None else ""
        st.badge(f"{llm_health['provider'].title()} online{lat}", icon=":material/check_circle:", color="green")
    else:
        st.badge(f"{llm_health['provider'].title()} offline", icon=":material/error:", color="red")
        st.caption(llm_health["detail"])

    if st.button("Refresh LLM status", icon=":material/refresh:", width="stretch"):
        _cached_llm_status.clear()
        st.rerun()

    show_viz = st.toggle("Show live workflow panel", value=True, key="show_graph_viz")

# Top header bar: title left, live animated status + LLM status right
title_col, status_col = st.columns([3, 2], vertical_alignment="center")
with title_col:
    st.title("Talent market scout agent", icon=":material/travel_explore:")
    st.caption("LangGraph + Adzuna + deterministic market intelligence")

with status_col:
    with st.container(border=True):
        top_row = st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute")
        with top_row:
            badge_slot = st.empty()
            state_tag = st.session_state.run_state
            if state_tag == "running":
                badge_slot.badge(f"Running: {st.session_state.active_node_id or '...'}", icon=":material/sync:", color="blue")
            elif state_tag == "paused":
                badge_slot.badge("Paused: awaiting review", icon=":material/pause_circle:", color="orange")
            elif state_tag == "failed":
                badge_slot.badge("Failed", icon=":material/error:", color="red")
            elif state_tag == "complete":
                dur = f" ({st.session_state.last_duration_s}s)" if st.session_state.last_duration_s else ""
                badge_slot.badge(f"Complete{dur}", icon=":material/check_circle:", color="green")
            else:
                badge_slot.badge("Ready", icon=":material/radio_button_checked:", color="gray")

            if llm_health["ok"]:
                st.badge(f"{llm_health['provider']}: {llm_health['model']}", icon=":material/bolt:", color="green")
            else:
                st.badge(f"{llm_health['provider']}: offline", icon=":material/warning:", color="red")

        status_box = st.empty()

# Two-column layout: main workspace on left, interactive live hover graph on right (hideable)
if show_viz:
    main_col, right_col = st.columns([1.45, 1.0], gap="large", vertical_alignment="top")
    with right_col:
        with st.container(border=True):
            hdr = st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute")
            with hdr:
                st.subheader("Live workflow", icon=":material/account_tree:")
                st.caption("Hover nodes for live details")
            st.markdown(":green-badge[Done] :blue-badge[Running] :orange-badge[Paused] :red-badge[Failed]")
            viz_slot = st.empty()
            _render_right_viz(viz_slot)
else:
    main_col = st.container()
    viz_slot = None

with main_col:
    with st.form("request_form"):
        raw_input = st.text_input(
            "Hiring request",
            placeholder="e.g., Mid-level Python developer in Bangalore (or ambiguous: Engineer in Texas)",
        )
        req_c1, req_c2 = st.columns(2)
        req_days = req_c1.number_input("Lookback days", min_value=1, max_value=90, value=30, key="req_days")
        req_target = req_c2.number_input("Target postings", min_value=10, max_value=500, value=50, key="req_target")
        submitted = st.form_submit_button("Run scout", icon=":material/play_arrow:", type="primary")

    if submitted and raw_input.strip():
        st.session_state.thread_id = str(uuid.uuid4())
        if _stream_graph(
            {
                "thread_id": st.session_state.thread_id,
                "raw_input": raw_input.strip(),
                "requested_date_days": int(req_days),
                "requested_target_postings": int(req_target),
            },
            status_box,
            badge_slot,
            viz_slot,
        ):
            st.rerun()

    if st.session_state.last_error:
        st.error(
            f"Run failed: {st.session_state.last_error}. Check your LLM provider status or Adzuna credentials and try again.",
            icon=":material/error:",
        )

    result = st.session_state.result or {}
    interrupts = result.get("__interrupt__") or []

    if interrupts:
        payload = interrupts[0].value
        tid = st.session_state.thread_id
        if payload.get("type") == "clarification":
            st.subheader("Clarification needed", icon=":material/help:")
            questions = payload.get("questions") or []
            with st.form("clarify_form"):
                answers = [st.text_input(q, key=f"q_{tid}_{i}") for i, q in enumerate(questions)]
                if st.form_submit_button("Submit clarifications", icon=":material/send:", type="primary"):
                    if _stream_graph(Command(resume=answers), status_box, badge_slot, viz_slot):
                        st.rerun()

        elif payload.get("type") == "plan_approval":
            st.subheader("Review & approve search plan", icon=":material/fact_check:")
            plan = payload.get("search_plan") or {}
            with st.form("plan_form"):
                titles_raw = st.text_input(
                    "Title variants (comma-separated)",
                    ", ".join(plan.get("title_variants", [])),
                    key=f"plan_titles_{tid}",
                )
                c1, c2 = st.columns(2)
                location = c1.text_input("Location", plan.get("location", ""), key=f"plan_loc_{tid}")
                country = c2.text_input("Adzuna country code", plan.get("country", "in"), key=f"plan_country_{tid}")
                e1, e2 = st.columns(2)
                seniority = e1.text_input("Seniority (optional)", plan.get("seniority") or "", key=f"plan_sen_{tid}")
                work_mode_opts = ["Any", "remote", "hybrid", "onsite"]
                curr_wm = plan.get("work_mode") if plan.get("work_mode") in work_mode_opts else "Any"
                work_mode = e2.selectbox(
                    "Work mode (optional)",
                    options=work_mode_opts,
                    index=work_mode_opts.index(curr_wm),
                    key=f"plan_wm_{tid}",
                )
                st.caption(
                    f"Scope from request: {int(plan.get('date_days', 30))} lookback days · "
                    f"Target {int(plan.get('target_postings', 50))} postings"
                )
                btn_c1, btn_c2 = st.columns([2, 1])
                approve_btn = btn_c1.form_submit_button("Approve & collect jobs", icon=":material/rocket_launch:", type="primary", width="stretch")
                cancel_btn = btn_c2.form_submit_button("Cancel run", icon=":material/cancel:", width="stretch")

                if approve_btn:
                    edited = {
                        "title_variants": [t.strip() for t in titles_raw.split(",") if t.strip()],
                        "location": location.strip(),
                        "country": country.strip().lower(),
                        "seniority": seniority.strip() or None,
                        "work_mode": None if work_mode == "Any" else work_mode,
                    }
                    if _stream_graph(Command(resume={"approved": True, "search_plan": edited}), status_box, badge_slot, viz_slot):
                        st.rerun()
                elif cancel_btn:
                    if _stream_graph(Command(resume={"approved": False, "abort": True}), status_box, badge_slot, viz_slot):
                        st.rerun()

    elif result.get("final_report"):
        report = FinalReport.model_validate(result["final_report"])
        md = result.get("report_markdown", "")
        loc_display = report.request.location or f"Country-wide ({report.request.country.upper()})"

        st.subheader(f"Market brief: {report.synthesis.suggested_title} — {loc_display}", icon=":material/analytics:")
        st.info(
            f"{report.synthesis.hiring_outlook} — {report.synthesis.outlook_reason}",
            icon=":material/insights:",
        )
        st.write(report.synthesis.executive_summary)

        k1, k2, k3 = st.columns(3)
        k1.metric("Unique postings", report.demand.total_postings, f"Confidence: {report.demand.confidence}", border=True, height="stretch")

        denom = report.demand.total_postings if report.demand.status == "ok" else report.collection.unique_relevant_count
        if report.salary.median_salary is not None:
            median_str = format_currency(report.salary.median_salary, report.salary.currency, include_lpa=False)
            lpa_note = f" ({report.salary.median_salary / 100000:.2f} LPA)" if report.salary.currency == "INR" else ""
            sal_delta = f"Disclosed: {report.salary.sample_size}/{denom} ({report.salary.disclosure_rate:.0%}){lpa_note}"
        else:
            median_str = "N/A"
            sal_delta = f"Disclosed: 0/{denom} (0%)"
        k2.metric("Annualized median", median_str, sal_delta, border=True, height="stretch")

        top_skill = report.skills.top_skills[0].skill if report.skills.top_skills else "N/A"
        top_skill_delta = f"{report.skills.top_skills[0].percentage:.0f}% of postings" if report.skills.top_skills else "No matches"
        k3.metric("Top requested skill", top_skill, top_skill_delta, border=True, height="stretch")

        if report.skills.top_skills:
            skills_df = pd.DataFrame(
                [{"Skill": s.skill, "Postings": s.count, "Share (%)": s.percentage} for s in report.skills.top_skills]
            )
            st.dataframe(
                skills_df,
                alt="Top requested skills ranked by unique posting count and share percentage",
                width="stretch",
                hide_index=True,
            )

        with st.expander("Full structured report (Markdown & JSON)", expanded=True, icon=":material/description:"):
            st.markdown(md)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download JSON",
            data=json.dumps(report.model_dump(), indent=2),
            file_name="market_brief.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )
        dl2.download_button(
            "Download Markdown",
            data=md,
            file_name="market_brief.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )
