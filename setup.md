# Setup Guide — Talent Market Scout Agent

Complete local setup, configuration, verification, and run guide for the Talent Market Scout Agent.

---

## 1. Prerequisites

- **Python:** `3.11` or `3.12` (recommended; verified locally with **Python 3.12.10** in `.venv`).
  > **Windows note:** Avoid Python 3.15 if Windows Application Control blocks compiled `.pyd` extensions such as `pandas._libs.join`; use Python 3.11 or 3.12 inside `.venv`.
- **Adzuna API credentials** (free developer account): <https://developer.adzuna.com/> (`ADZUNA_APP_ID` and `ADZUNA_APP_KEY`).
- **LLM provider (choose one):**
  - **Local Ollama** (<https://ollama.com/>) running locally (e.g., `llama3.1:8b` or another tool/JSON-capable model), **or**
  - **OpenRouter** (<https://openrouter.ai/>) API key and model slug (e.g., `openai/gpt-4o-mini`).

---

## 2. Create Virtual Environment & Install Dependencies

From the project root (`scout Agent/`):

### Windows PowerShell
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the environment imports cleanly:
```powershell
.\.venv\Scripts\python.exe -c "import langgraph, langchain, streamlit, pydantic, pandas, numpy, pytest; print('Environment OK')"
```

---

## 3. Configure `.env`

Copy `.env.example` to `.env` (never commit `.env`—it is ignored by `.gitignore`):

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your credentials and runtime settings:

```dotenv
# LLM Provider: "ollama" or "openrouter"
LLM_PROVIDER=ollama

# Local Ollama configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# OpenRouter configuration (used when LLM_PROVIDER=openrouter)
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Adzuna Jobs API credentials (https://developer.adzuna.com/)
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key

# Runtime controls
LLM_TEMPERATURE=0
LLM_TIMEOUT=90
LLM_MAX_RETRIES=2
MAX_SEARCH_RETRIES=2
MAX_CLARIFICATION_QUESTIONS=3
MAX_POSTINGS=200
BATCH_SIZE=50
MIN_SUFFICIENT_POSTINGS=15
```

### If Using Ollama Locally
Start Ollama and pull your model before running the agent:
```powershell
ollama serve
ollama pull llama3.1:8b
```

### If Using OpenRouter
Set `LLM_PROVIDER=openrouter`, fill `OPENROUTER_API_KEY`, and set `OPENROUTER_MODEL` (for example `openai/gpt-4o-mini`).

---

## 4. Verify Offline Test Suite

Run the full mocked `pytest` suite (no API keys or network required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

This verifies:
- Request parsing, ambiguity detection, and `interrupt()` / `Command(resume=...)`
- Plan-approval gating before Adzuna calls
- Adzuna pagination, normalization, country mapping, timeout/429 handling, and max-2 broadening loop
- Deterministic deduplication, salary standardization/exclusions, per-posting skill counting, and `>200` posting batching
- Parallel branch failure isolation and JSON/Markdown consistency

---

## 5. Run the Agent

### Option A — Streamlit Web UI (Recommended for Interactive Demos)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
1. Enter a hiring request (clear e.g. `Data Analyst, Bangalore`, or ambiguous e.g. `Engineer, Texas`).
2. Answer any clarification questions if paused.
3. Review/edit the proposed `SearchPlan` (title variants, location, 2-letter Adzuna `country` code, optional seniority, and work mode; lookback days and target postings are preserved from your initial request) and click **Approve & Collect Jobs**.
4. Inspect the Market Brief and download `market_brief.json` or `market_brief.md`.

### Option B — CLI Runner & Generating `samples/`
Run interactively from the terminal and save JSON + Markdown outputs under `samples/`:

```powershell
# 1. Clear request (skips clarification, pauses at plan approval)
.\.venv\Scripts\python.exe run_cli.py --query "Data Analyst, Bangalore" --save-sample clear_request_run

# 2. Ambiguous request (triggers clarification + plan approval)
.\.venv\Scripts\python.exe run_cli.py --query "Engineer, Texas" --save-sample ambiguous_request_run
```

*(Pass `--auto-approve` to skip the interactive `[Y/n]` prompt on the search plan during scripted runs.)*

---

## 6. Project Structure Reference

- `app.py` — Streamlit UI handling both `interrupt()` checkpoints and report downloads
- `run_cli.py` — CLI runner and `samples/` exporter
- `src/config/settings.py` — `.env` settings validation
- `src/models/schemas.py` — Pydantic models (`HiringRequest`, `SearchPlan`, `JobPosting`, `FinalReport`, etc.)
- `src/services/llm_factory.py` — Ollama / OpenRouter chat factory + structured retry helper
- `src/tools/` — Adzuna HTTP client (`adzuna_client.py`) and `@tool` wrapper (`adzuna_tool.py`)
- `src/analysis/` — Deterministic deduplication, demand, salary, skills, and hiring-outlook rules
- `src/graph/` — `AgentState`, conditional routing, and `StateGraph` (`MemorySaver`)
- `src/nodes/` — Request, planning, collection, parallel analysis branches, and synthesis/reporting
- `src/reporting/renderer.py` — Markdown renderer strictly from `FinalReport`
- `langgraph_workflow.png` — Exported diagram of the compiled `StateGraph`
- `samples/` — Saved `clear_request_run` and `ambiguous_request_run` JSON, Markdown, and clarification Q&A outputs
- `WRITEUP.md` / `AI_NOTES.md` — One-page technical write-up and engineering decision notes
- `tests/` — Offline unit and end-to-end graph tests

---

## 7. Pre-Submission GitHub Hygiene Checklist

Before pushing to a public GitHub repository:
1. Confirm `.gitignore` excludes `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `plan/`, and `PROJECT_PLAN.md`.
2. Verify no API keys appear in tracked files (`git status` and `git diff` check).
3. Include `samples/clear_request_run/` and `samples/ambiguous_request_run/` (`brief.json` and `brief.md`), plus `README.md` and `WRITEUP.md`.
