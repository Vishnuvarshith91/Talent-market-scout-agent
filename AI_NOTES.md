# AI Notes & Engineering Decisions

- **Backend-first build:** All Pydantic schemas, Adzuna client/tool, deterministic analytics, LangGraph routing, and pytest mocks were implemented and tested before the Streamlit UI (`app.py`).
- **Adzuna country & period safety:** Word-boundary country resolution checks country names before city names (so `"London, Canada"` resolves to `"ca"`), and `_infer_adzuna_period` guards against hourly/daily rates skewing annual medians.
- **Predicted salary exclusion & multi-currency parsing:** Filtered `salary_is_predicted` records out of disclosed compensation percentiles while reporting excluded counts in `SalaryAnalysis`, and added multi-currency description regex + bounded LLM fallback.
- **Relevance & composite deduplication:** Added deterministic role-keyword relevance filtering (`filter_relevant_postings`) and 3-tier deduplication (`source_id`, clean URL, and `(title, company, location)` repost matching) alongside a `CollectionSummary` block in `FinalReport`.
- **Ollama `llama3.1:8b` compatibility:** Gated `reasoning=False` to thinking models only (`qwen3`, `deepseek`, `qwq`) so `llama3.1:8b` avoids `think=False` 400 errors, encouraged `@tool` calls via `tool_choice`, and guarded `understand_request`/`create_search_plan` against hallucinated `work_mode` or unreplaced broad locations.
- **Parallel safety & test suite:** Used distinct branch keys (`demand_result`, `salary_result`, `skills_result`) and `Annotated[list[str], operator.add]` reducers in `AgentState`; verified `.venv` (Python 3.12.10) passes the full offline `pytest` suite.
