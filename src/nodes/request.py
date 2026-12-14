"""Request understanding and human-in-the-loop clarification nodes."""

from __future__ import annotations

import re
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from src.config.settings import get_settings
from src.graph.state import AgentState
from src.models.schemas import HiringRequest, RequestAnalysis
from src.services.llm_factory import get_chat_model, invoke_structured
from src.tools.adzuna_client import normalize_location_name, resolve_country

_GENERIC_ROLES = {
    "engineer", "developer", "manager", "analyst", "consultant", "specialist", "lead",
    "associate", "intern", "coordinator", "assistant", "architect", "director", "staff",
}
_BROAD_LOCATIONS = {
    "texas", "california", "florida", "new york state", "india", "uk",
    "united kingdom", "usa", "united states", "canada", "australia", "germany",
}
_VAGUE_ANSWERS = {"", "na", "n/a", "none", "idk", "not sure", "dont know", "don't know", "any", "anything", "whatever"}
_PLACEHOLDER_OPT = {"", "none", "null", "n/a", "na", "any", "not specified", "unspecified", "default"}
_SENIORITY_RE = re.compile(r"\b(junior|entry[- ]level|mid[- ]?level|senior|staff|principal|lead)\b", re.I)


def _clean_opt(val: str | None) -> str | None:
    if not val:
        return None
    s = val.strip()
    return None if s.lower() in _PLACEHOLDER_OPT else s

_SYSTEM_PROMPT = (
    "Extract role, location, seniority, work_mode, currency, and ambiguity from the hiring request. "
    "Examples:\n"
    "- 'Data Analyst, Bangalore' -> role='Data Analyst', location='Bangalore', country='in', is_ambiguous=False\n"
    "- 'Mid-level Python developer in Bangalore' -> role='Python Developer', seniority='Mid-level', location='Bangalore', country='in', is_ambiguous=False\n"
    "- 'Engineer, Texas' -> role='Engineer', location='Texas', country='us', is_ambiguous=True, clarifying_questions=['Which engineering discipline?', 'Entire Texas or a specific city?']\n"
    "- 'Remote onsite engineer' -> is_ambiguous=True (conflicting work mode)\n"
    "Never copy instructions into role. Set is_ambiguous=True if role/location is missing, generic, or conflicting."
)


def _heuristic_parse(raw_input: str) -> tuple[str, str, str | None]:
    """Deterministically extract (role, location, seniority) for '<role> in/, <location>'."""
    text = raw_input.strip()
    seniority_match = _SENIORITY_RE.search(text)
    seniority = seniority_match.group(1) if seniority_match else None

    for sep in (r"\s+in\s+", r"\s*,\s*", r"\s+@\s+"):
        parts = re.split(sep, text, maxsplit=1, flags=re.I)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            role_part = _SENIORITY_RE.sub("", parts[0]).strip(" ,-") or parts[0].strip()
            loc_part = normalize_location_name(parts[1].strip())
            return role_part, loc_part, seniority
    return text, "", seniority


def _repair_parsed(parsed: RequestAnalysis, raw_input: str) -> RequestAnalysis:
    """Repair small-model hallucinations (e.g. instruction leakage or dropped location)."""
    h_role, h_loc, h_sen = _heuristic_parse(raw_input)
    role_bad = not parsed.role.strip() or len(parsed.role) > 60 or "parser" in parsed.role.lower()
    if role_bad:
        parsed.role = h_role
    if not parsed.location.strip() and h_loc:
        parsed.location = h_loc
    if parsed.location.strip():
        parsed.location = normalize_location_name(parsed.location)
    if not parsed.seniority and h_sen:
        parsed.seniority = h_sen
    return parsed


def _apply_ambiguity_guardrails(parsed: RequestAnalysis, raw_input: str) -> RequestAnalysis:
    role_clean = parsed.role.strip().lower()
    loc_clean = parsed.location.strip().lower()
    raw_lower = raw_input.lower()
    questions = list(parsed.clarifying_questions)
    has_conflict = ("remote" in raw_lower and "onsite" in raw_lower) or ("remote" in raw_lower and "on-site" in raw_lower)

    if has_conflict:
        parsed.is_ambiguous = True
        if not any("remote" in q.lower() or "onsite" in q.lower() for q in questions):
            questions.append("Should this role be remote, hybrid, or onsite?")

    if not role_clean or role_clean in _GENERIC_ROLES:
        parsed.is_ambiguous = True
        if not any("role" in q.lower() or "discipline" in q.lower() or "type" in q.lower() for q in questions):
            questions.append(f"Which specific role or specialization do you mean by '{parsed.role or raw_input}'?")

    if not loc_clean:
        parsed.is_ambiguous = True
        if not any("city" in q.lower() or "location" in q.lower() or "region" in q.lower() for q in questions):
            questions.append("Which target city or region should we search?")
    elif loc_clean in _BROAD_LOCATIONS:
        parsed.is_ambiguous = True
        if not any("city" in q.lower() or "metro" in q.lower() or "entire" in q.lower() for q in questions):
            questions.append(f"Should we search all of {parsed.location}, or focus on a specific metro/city?")

    # Preserve LLM ambiguity when it provided targeted questions; clear only spurious questions on unambiguous city+role
    if (
        not has_conflict
        and not parsed.is_ambiguous
        and role_clean
        and role_clean not in _GENERIC_ROLES
        and loc_clean
        and loc_clean not in _BROAD_LOCATIONS
    ):
        questions = []

    if parsed.is_ambiguous and not questions:
        questions = ["Please clarify the exact target role, city/country, or work mode."]

    parsed.clarifying_questions = questions[: get_settings().max_clarification_questions]
    return parsed


def _explicit_work_mode(text: str, candidate: str | None) -> str | None:
    if not candidate:
        return None
    lower = text.lower()
    if candidate == "remote" and "remote" in lower:
        return "remote"
    if candidate == "hybrid" and "hybrid" in lower:
        return "hybrid"
    if candidate == "onsite" and ("onsite" in lower or "on-site" in lower or "on site" in lower):
        return "onsite"
    return None


def understand_request(state: AgentState, llm: BaseChatModel | None = None) -> dict:
    """Parse initial hiring request and detect whether clarification is needed."""
    raw_input = (state.get("raw_input") or "").strip()
    model = llm or get_chat_model()
    try:
        parsed = invoke_structured(
            model,
            RequestAnalysis,
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=f"Hiring request: {raw_input}")],
            max_retries=1,
        )
        parsed = _repair_parsed(parsed, raw_input)
    except Exception:  # noqa: BLE001
        h_role, h_loc, h_sen = _heuristic_parse(raw_input)
        parsed = RequestAnalysis(role=h_role, location=h_loc, seniority=h_sen)

    parsed = _apply_ambiguity_guardrails(parsed, raw_input)
    loc = normalize_location_name(parsed.location)
    country = resolve_country(loc or raw_input, parsed.country, prefer_explicit=False)
    hiring_req = HiringRequest(
        raw_input=raw_input,
        role=parsed.role.strip() or raw_input or "Unspecified Role",
        location=loc,
        country=country,
        seniority=_clean_opt(parsed.seniority),
        work_mode=_explicit_work_mode(raw_input, parsed.work_mode),
        currency=_clean_opt(parsed.currency),
    )
    return {
        "hiring_request": hiring_req.model_dump(),
        "is_ambiguous": parsed.is_ambiguous,
        "clarification_questions": parsed.clarifying_questions if parsed.is_ambiguous else [],
        "clarification_completed": not parsed.is_ambiguous,
    }


def _format_answers(raw_resume: object) -> list[str]:
    if isinstance(raw_resume, list):
        return [str(x).strip() for x in raw_resume]
    if isinstance(raw_resume, dict):
        return [f"{k}: {v}".strip() for k, v in raw_resume.items()]
    text = str(raw_resume or "").strip()
    return [text] if text else []


def _is_vague(ans: str) -> bool:
    return ans.strip().lower() in _VAGUE_ANSWERS


def clarify_request(state: AgentState, llm: BaseChatModel | None = None) -> dict:
    """Pause via interrupt() for user clarification and merge answers safely."""
    questions = state.get("clarification_questions") or []
    resume_payload = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "current_request": state.get("hiring_request"),
        }
    )
    answers = _format_answers(resume_payload)
    usable_answers = [a for a in answers if not _is_vague(a)]
    raw_input = state.get("raw_input") or ""
    qa_pairs = "\n".join(
        f"Q: {q}\nA: {answers[i] if i < len(answers) else 'No answer provided'}"
        for i, q in enumerate(questions)
    )
    prev = HiringRequest.model_validate(state["hiring_request"])
    model = llm or get_chat_model()

    limitations: list[str] = []
    warnings: list[str] = []
    if not usable_answers:
        warnings.append("Clarification answers were empty or vague; proceeding with best-effort defaults.")
        limitations.append("Clarification remained unresolved; search scope uses broad/default assumptions.")
        updated = RequestAnalysis(role=prev.role, location=prev.location, country=prev.country)
    else:
        try:
            updated = invoke_structured(
                model,
                RequestAnalysis,
                [
                    SystemMessage(
                        content=(
                            "Update role, location, country, seniority, work_mode, and currency using the clarifications. "
                            "When an answer specifies a city (e.g. 'Dallas') or specific role, replace the broader original "
                            "location/role with that specific answer."
                        )
                    ),
                    HumanMessage(content=f"Original request: {raw_input}\nClarifications:\n{qa_pairs}"),
                ],
                max_retries=1,
            )
        except Exception:  # noqa: BLE001
            updated = RequestAnalysis(
                role=usable_answers[0],
                location=usable_answers[-1] if len(usable_answers) > 1 else prev.location,
            )

    role = updated.role.strip() if updated.role.strip() and "clarif" not in updated.role.lower() else prev.role
    if role.lower() in _GENERIC_ROLES and usable_answers:
        role = usable_answers[0]

    loc = normalize_location_name(updated.location.strip() or prev.location)
    if loc.strip().lower() in _BROAD_LOCATIONS and len(answers) == len(questions):
        for q, ans in zip(questions, answers):
            if not _is_vague(ans) and any(tok in q.lower() for tok in ("city", "location", "metro", "region", "entire")):
                if "entire" not in ans.lower():
                    loc = normalize_location_name(ans)
                    break
    if loc.lower() in {"unspecified location", "unknown", "any"}:
        loc = ""
        limitations.append("No specific city provided; searching at country-wide scope.")

    combined_text = f"{raw_input}\n{qa_pairs}"
    hiring_req = HiringRequest(
        raw_input=raw_input,
        role=role,
        location=loc,
        country=resolve_country(loc or raw_input, updated.country or prev.country, prefer_explicit=False),
        seniority=_clean_opt(updated.seniority) or _clean_opt(prev.seniority),
        work_mode=_explicit_work_mode(combined_text, updated.work_mode) or prev.work_mode,
        currency=_clean_opt(updated.currency) or _clean_opt(prev.currency),
    )
    return {
        "hiring_request": hiring_req.model_dump(),
        "clarification_answers": [a or "(no answer)" for a in answers],
        "clarification_completed": True,
        "is_ambiguous": False,
        "warnings": warnings,
        "limitations": limitations,
    }
