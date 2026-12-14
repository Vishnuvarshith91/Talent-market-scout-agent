"""Interactive ECharts LangGraph workflow builder with live node status and hover tooltips."""

from __future__ import annotations

from typing import Any
from src.analysis.salary import format_currency

_NODES_META: list[tuple[str, str, int, int]] = [
    ("understand_request", "Understand Request", 180, 30),
    ("clarify_request", "Clarify (HITL)", 55, 115),
    ("create_search_plan", "Search Plan", 180, 195),
    ("approve_search_plan", "Approve Plan (HITL)", 180, 275),
    ("collect_jobs", "Collect Jobs (Adzuna)", 180, 360),
    ("broaden_search", "Broaden (<=2x)", 350, 360),
    ("analyse_demand", "Demand", 55, 455),
    ("analyse_salary", "Salary", 180, 455),
    ("analyse_skills", "Skills", 305, 455),
    ("synthesise_market", "Market Synthesis", 180, 545),
    ("generate_report", "Final Report", 180, 625),
]

_EDGES: list[tuple[str, str, bool]] = [
    ("understand_request", "clarify_request", True),
    ("understand_request", "create_search_plan", True),
    ("clarify_request", "create_search_plan", False),
    ("create_search_plan", "approve_search_plan", False),
    ("approve_search_plan", "collect_jobs", True),
    ("collect_jobs", "broaden_search", True),
    ("broaden_search", "collect_jobs", False),
    ("collect_jobs", "analyse_demand", True),
    ("collect_jobs", "analyse_salary", True),
    ("collect_jobs", "analyse_skills", True),
    ("analyse_demand", "synthesise_market", False),
    ("analyse_salary", "synthesise_market", False),
    ("analyse_skills", "synthesise_market", False),
    ("synthesise_market", "generate_report", False),
]

_STATE_STYLES: dict[str, tuple[str, str, str]] = {
    "done": ("#14532d", "#22c55e", "Done"),
    "running": ("#1e3a8a", "#60a5fa", "Running now"),
    "paused": ("#78350f", "#f59e0b", "Paused (HITL)"),
    "failed": ("#7f1d1d", "#ef4444", "Failed"),
    "skipped": ("#1e293b", "#475569", "Skipped"),
    "pending": ("#0f172a", "#475569", "Pending"),
}


def _node_detail(node_id: str, state: dict[str, Any], status_tag: str) -> str:
    req = state.get("hiring_request") or {}
    plan = state.get("search_plan") or {}
    dem = state.get("demand_result") or {}
    sal = state.get("salary_result") or {}
    skl = state.get("skills_result") or {}
    syn = state.get("market_synthesis") or {}

    if status_tag == "pending":
        return "Waiting to execute"
    if status_tag == "skipped":
        return "Skipped"
    if status_tag == "running":
        return "Executing right now..."

    if node_id == "understand_request" and req:
        return f"Role: {req.get('role', '')} | Location: {req.get('location') or 'country-wide'} ({req.get('country', '')})"
    if node_id == "clarify_request":
        if status_tag == "paused":
            qs = state.get("clarification_questions") or []
            return f"Waiting for {len(qs)} answer(s) in left panel"
        ans = state.get("clarification_answers") or []
        return f"Applied {len(ans)} clarification answer(s)"
    if node_id == "create_search_plan" and plan:
        return (
            f"Titles: {', '.join(plan.get('title_variants', [])[:2])} | "
            f"Country: {plan.get('country', '')} | {plan.get('date_days', 30)}d / target {plan.get('target_postings', 50)}"
        )
    if node_id == "approve_search_plan":
        if status_tag == "paused":
            return (
                f"Review & approve plan ({plan.get('location') or 'country-wide'}, {plan.get('country', '')}, "
                f"{plan.get('date_days', 30)}d, target {plan.get('target_postings', 50)})"
            )
        return (
            f"Approved ({plan.get('country', '')}, {plan.get('date_days', 30)}d, "
            f"target {plan.get('target_postings', 50)})"
        )
    if node_id == "collect_jobs":
        cleaned = state.get("cleaned_postings") or []
        att = int(state.get("collection_attempts") or 0)
        retries = max(0, att - 1)
        return f"Collected {len(cleaned)} unique relevant postings (attempt {att}, {retries} retry/retries)"
    if node_id == "broaden_search":
        att = int(state.get("collection_attempts") or 0)
        return f"Broadened query after attempt {att} (max 2 retries)"
    if node_id == "analyse_demand" and dem:
        return f"{dem.get('total_postings', 0)} unique | {dem.get('unique_employers_count', 0)} employers | {dem.get('confidence', 'Low')}"
    if node_id == "analyse_salary" and sal:
        if sal.get("status") == "failed":
            return f"Failed: {sal.get('error', 'error')}"
        med = format_currency(sal.get("median_salary"), sal.get("currency"))
        rate = sal.get("disclosure_rate", 0.0)
        return f"{sal.get('currency') or 'N/A'} median: {med} | Disclosed: {sal.get('sample_size', 0)} ({rate:.0%})"
    if node_id == "analyse_skills" and skl:
        top = [s.get("skill", "") for s in (skl.get("top_skills") or [])[:3]]
        return f"Top skills: {', '.join(top) or 'None'} (n={skl.get('analysed_postings', 0)})"
    if node_id == "synthesise_market" and syn:
        return f"Outlook: {syn.get('hiring_outlook', '')}"
    if node_id == "generate_report":
        return "Validated JSON & Markdown brief ready"
    return status_tag.title()


def build_workflow_echarts_option(
    completed_nodes: list[str],
    active_node_id: str | None,
    run_state: str,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ECharts 6.1 graph option reflecting real-time node states and hover details."""
    state = state or {}
    done_set = set(completed_nodes)
    interrupts = state.get("__interrupt__") or []
    paused_type = interrupts[0].value.get("type") if interrupts else None

    node_statuses: dict[str, str] = {}
    for node_id, _, _, _ in _NODES_META:
        if run_state == "paused" and (
            (paused_type == "clarification" and node_id == "clarify_request")
            or (paused_type == "plan_approval" and node_id == "approve_search_plan")
        ):
            node_statuses[node_id] = "paused"
        elif run_state == "running" and active_node_id == node_id:
            node_statuses[node_id] = "running"
        elif run_state == "failed" and active_node_id == node_id:
            node_statuses[node_id] = "failed"
        elif node_id in done_set:
            if node_id == "analyse_demand" and (state.get("demand_result") or {}).get("status") == "failed":
                node_statuses[node_id] = "failed"
            elif node_id == "analyse_salary" and (state.get("salary_result") or {}).get("status") == "failed":
                node_statuses[node_id] = "failed"
            elif node_id == "analyse_skills" and (state.get("skills_result") or {}).get("status") == "failed":
                node_statuses[node_id] = "failed"
            else:
                node_statuses[node_id] = "done"
        elif node_id == "clarify_request" and "create_search_plan" in done_set:
            node_statuses[node_id] = "skipped"
        elif node_id == "broaden_search" and any(n in done_set for n in ("analyse_demand", "synthesise_market")):
            node_statuses[node_id] = "skipped"
        else:
            node_statuses[node_id] = "pending"

    nodes_data = []
    for node_id, title, x, y in _NODES_META:
        st_tag = node_statuses[node_id]
        fill, border, badge = _STATE_STYLES[st_tag]
        detail = _node_detail(node_id, state, st_tag)
        nodes_data.append(
            {
                "name": title,
                "x": x,
                "y": y,
                "value": f"[{badge}] {detail}",
                "symbol": "roundRect",
                "symbolSize": [
                    132 if node_id in {"analyse_demand", "analyse_salary", "analyse_skills", "broaden_search", "clarify_request"} else 168,
                    36,
                ],
                "itemStyle": {
                    "color": fill,
                    "borderColor": border,
                    "borderWidth": 2.5 if st_tag in {"running", "paused", "failed"} else 1.5,
                    "borderRadius": 8,
                    "shadowBlur": 12 if st_tag in {"running", "paused", "failed"} else 0,
                    "shadowColor": border,
                },
                "label": {
                    "show": True,
                    "color": "#f8fafc",
                    "fontSize": 11,
                    "fontWeight": "bold" if st_tag in {"running", "paused", "done", "failed"} else "normal",
                },
            }
        )

    id_to_title = {nid: title for nid, title, _, _ in _NODES_META}
    links_data = []
    for src, dst, is_cond in _EDGES:
        traversed = src in done_set and (dst in done_set or node_statuses[dst] in {"running", "paused"})
        links_data.append(
            {
                "source": id_to_title[src],
                "target": id_to_title[dst],
                "lineStyle": {
                    "color": "#22c55e" if traversed else "#64748b",
                    "width": 2.2 if traversed else 1.3,
                    "type": "dashed" if is_cond else "solid",
                    "curveness": 0.22 if (src == "broaden_search" or dst == "broaden_search") else 0.04,
                },
            }
        )

    return {
        "tooltip": {
            "trigger": "item",
            "confine": True,
            "formatter": "{b}<br/>{c}",
        },
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": False,
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": [4, 8],
                "data": nodes_data,
                "links": links_data,
                "emphasis": {
                    "focus": "adjacency",
                    "lineStyle": {"width": 3},
                },
            }
        ],
    }
