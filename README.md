# Talent Market Scout Agent

A human-in-the-loop LangGraph + LangChain agent that turns a hiring request into an evidence-backed talent market brief using real Adzuna job postings, deterministic Python analytics, and structured Pydantic output.

## Documentation & Samples
- **Setup & Installation:** [setup.md](setup.md)
- **Architecture & Technical Write-Up:** [WRITEUP.md](WRITEUP.md)
- **AI Engineering Notes:** [AI_NOTES.md](AI_NOTES.md)
- **Live Sample Runs:**
  - Clear request (`Data Analyst, Bangalore`): [samples/clear_request_run/](samples/clear_request_run) (`brief.json`, `brief.md`, `clarification_qa.json`)
  - Ambiguous request (`Engineer, Texas`): [samples/ambiguous_request_run/](samples/ambiguous_request_run) (`brief.json`, `brief.md`, `clarification_qa.json`)

## Architecture Overview
1. **Understand & Clarify (`understand_request` -> `clarify_request`)**: Parses role, location, country, seniority, work mode, and currency. If ambiguous or conflicting, pauses via LangGraph `interrupt()` with 1–3 targeted questions and resumes via `Command(resume=...)`.
2. **Search Planning & Approval (`create_search_plan` -> `approve_search_plan`)**: Proposes title variants, country code, lookback window, target count, seniority, and work mode, then pauses via `interrupt()` so the recruiter can approve, edit, or abort before any API call runs.
3. **Collection & Broadening (`collect_jobs` -> `broaden_search`)**: Binds the Adzuna `@tool` (`search_adzuna_jobs`) to the model, filters off-topic hits, deduplicates across `source_id`, URL, and composite `(title, company, location)` reposts, and executes a 2-step relaxation ladder (up to 2 retries) when relevant volume is below target.
4. **Parallel Analysis (`analyse_demand`, `analyse_salary`, `analyse_skills`)**: Runs all three branches concurrently with per-branch error isolation, multi-currency/INR description fallback, hourly/daily sanity guards, and per-posting unique skill counting.
5. **Synthesis & Reporting (`synthesise_market` -> `generate_report`)**: Applies explicit Python rules for Hiring Outlook, verifies LLM narrative consistency against computed metrics, validates `FinalReport` via Pydantic, and renders synchronized JSON and Markdown.

## Documented Confidence & Hiring-Outlook Rules
- **Demand & Skills Confidence:** `High` (`>= 30` unique relevant postings), `Medium` (`10–29`), `Low` (`< 10`).
- **Salary Confidence:** `High` (`>= 10` employer-disclosed comparable salaries), `Medium` (`5–9`), `Low` (`< 5`). Predicted Adzuna salaries (`salary_is_predicted`) are excluded.
- **Hiring Outlook Rules:**
  - `Hard to fill`: `total_postings >= 60`, `unique_employers_count >= 4`, and (`recent_14d_ratio >= 50%` or `distinct_skills >= 10`).
  - `Favourable`: `0 < total_postings < 20` and `recent_14d_ratio < 40%`.
  - `Competitive`: all remaining active markets (and `total_postings == 0` is explicitly flagged as an inconclusive low-evidence placeholder).

## Quick Start
See [setup.md](setup.md) for full instructions.
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Known Limitations
- **Adzuna snippet truncation:** Search results often return truncated job descriptions (~500 chars), limiting skill and description-salary extraction to visible text.
- **Vacancy proxy vs. candidate supply:** Job posting counts measure active online job ads, not total candidate availability or offline hiring.
- **Predicted salaries excluded:** Adzuna `salary_is_predicted` records are excluded from compensation percentiles so disclosure rates and medians reflect employer-stated pay only; mixed currencies are separated rather than converted.
- **Process-local checkpointing:** `MemorySaver` stores thread checkpoints in memory only; restarting the process clears active paused sessions.
- **Sequential LLM batching:** `>200` posting skill/salary extraction batches execute sequentially in bounded chunks (`BATCH_SIZE=50`) rather than distributed `Send` workers.
