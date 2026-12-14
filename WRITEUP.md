# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture & State Design
The agent is built as an explicit LangGraph `StateGraph` backed by a typed `AgentState` (`TypedDict`). Graph state separates raw inputs (`raw_input`, `raw_postings`), normalized domain records (`hiring_request`, `search_plan`, `cleaned_postings`), independent parallel branch results (`demand_result`, `salary_result`, `skills_result`), and reducer-backed operational logs (`warnings`, `errors`, `assumptions`, `limitations` using `operator.add`).

All numerical calculations—relevance filtering, 3-tier deduplication (`source_id`, URL, composite `(title, company, location)`), recency counts, employer dispersion (`unique_employers_count`), annualized salary midpoints/percentiles, per-posting unique skill counting, confidence tiers, and hiring-outlook classification—execute deterministically in Python (`src/analysis/`). The LLM (`llama3.1:8b` via Ollama or OpenRouter via `BaseChatModel`) is confined to request parsing, search-plan generation, `search_adzuna_jobs` `@tool` invocation, optional batched extraction, and verified narrative phrasing via Pydantic `with_structured_output`.

## 2. Human-in-the-Loop Pause & Resume
The graph implements two `interrupt()` checkpoints backed by `MemorySaver` and a stable `thread_id`:
1. **Clarification gate (`clarify_request`):** Triggered conditionally when `understand_request` detects missing, generic, or conflicting role/location/work-mode details (e.g., `"Engineer, Texas"`). Clear requests (e.g., `"Data Analyst, Bangalore"`) skip this node. Resuming with `Command(resume=answers)` merges clarifications into `HiringRequest` and logs limitations if answers remain vague.
2. **Search-plan approval (`approve_search_plan`):** Pauses before `collect_jobs` so the user can approve, edit (`title_variants`, `location`, `country`, `seniority`, `work_mode`), or abort cleanly. Conditional routing prevents Adzuna calls until `plan_approved=True`.

## 3. Failure Modes & Mitigations
- **API sparsity, rate limits & timeouts:** HTTP 429/5xx errors use bounded backoff respecting `Retry-After`; low relevant posting counts trigger a 2-step deterministic broadening ladder (`broaden_search`, max 2 retries), after which the agent continues and discloses sample limitations.
- **Misleading salary data:** Predicted Adzuna salaries (`salary_is_predicted=True`) and hourly/daily contract-rate outliers are separated from annual disclosed-pay percentiles, mixed currencies are excluded rather than averaged, and description regex/LLM fallbacks preserve raw matched text.
- **Small local model tool/JSON errors:** `invoke_structured` retries schema validation with repair feedback; `llm_factory` gates `reasoning=False` to thinking models only so `llama3.1:8b` never hits `think=False` 400 errors; `collect_jobs` binds `@tool` with `tool_choice` and falls back to executing the approved `SearchPlan` if a model emits no tool calls; and `validate_narrative` rejects LLM summaries that contradict verified counts or outlook labels.
- **Branch failure isolation:** Each parallel analysis node catches exceptions into its own typed status object (`status="failed"`), preserving valid sibling branches in `FinalReport` (`collection`, `demand`, `salary`, `skills`, `synthesis`, `run_notes`).

## 4. What's Next
- Swap `MemorySaver` for `SqliteSaver` / `PostgresSaver` for durable cross-restart checkpointing.
- Add LangGraph `Send` fan-out for parallel LLM skill batches on large corpora (`>200` postings).
- Add a second jobs source behind the same `JobPosting` schema and a `LangGraph Store` for cross-run user preferences (default currency/country).
