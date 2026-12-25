# CareerLens-AI (AxiomForge)

### Multi-Agent Career Intelligence Platform

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)](https://www.trychroma.com/)
[![CI](https://github.com/shanushekhawat7773-blip/CareerLens-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/shanushekhawat7773-blip/CareerLens-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **GitHub Repository:** [shanushekhawat7773-blip/CareerLens-AI](https://github.com/shanushekhawat7773-blip/CareerLens-AI)

**CareerLens-AI (AxiomForge)** is an evidence-backed, multi-agent career analysis platform built with **LangGraph, FastAPI, Pydantic v2, ChromaDB, Streamlit, pytest, and Docker**.

Upload a resume (**PDF**) and paste an internship description. CareerLens-AI returns:
- A **deterministic Python match score (0–100)** with exact supporting resume lines cited verbatim
- **Missing skills** separated into required vs. preferred
- **Suggested resume bullet rewrites**, persisted **only after explicit human approval**
- A **4-week learning plan** prioritized around your gaps
- **10 targeted interview questions** grounded in your resume and job description

---

## Architecture

```mermaid
flowchart LR
    U["User (Streamlit UI)"] --> API["FastAPI Backend (/analyze)"]
    API --> PDF["Hardened PDF Parser"]
    PDF --> R["1. Router Agent"]
    R -->|invalid_input| END1["Error Response"]
    R --> P["2. Parser Agent\n(Prompt-Injection Guard)"]
    P --> M["3. Matcher Agent\n(Dual-Doc RAG + Python Score)"]
    M -->|quick_match| END2["Score Report"]
    M --> C["4. Coach Agent\n(Bullets, 4-Wk Plan, 10 Qs)"]
    C --> V["5. Reviewer Agent\n(Grounding & Metric Guard)"]
    V -->|"Unsupported claims\n(retry <= 2)"| C
    V -->|"Grounded / retries exhausted"| H["Human Approval Gate\nLangGraph interrupt()"]
    H -->|"POST /analyze/{run_id}/approve\nCommand(resume=...)"| S[("Saved Approved Bullets\ndata/approved_bullets.json")]
```

### Agents
1. **Router** ([app/agents/router.py](app/agents/router.py)): Routes requests to `full_analysis`, `quick_match`, `interview_prep`, `bullet_rewrite`, or `invalid_input`.
2. **Parser** ([app/agents/parser.py](app/agents/parser.py)): Scans both documents for prompt-injection directives, fences untrusted text in XML tags (`<resume_data>`, `<job_description_data>`), strips hijack lines, and extracts structured `ResumeProfile` and `JobProfile` models.
3. **Matcher** ([app/agents/matcher.py](app/agents/matcher.py)): Indexes **both** documents line-by-line into the vector store (`ChromaDB` primary, automatic transparent `SQLite + NumPy` cosine fallback when Windows lacks `vcruntime140_1.dll`), verifies every quote is a literal substring of the resume, and computes the score in pure Python.
4. **Coach** ([app/agents/coach.py](app/agents/coach.py)): Writes bullet improvements (preserving existing facts), a 4-week learning plan, and 10 interview questions.
5. **Reviewer** ([app/agents/reviewer.py](app/agents/reviewer.py)): Rejects invented numbers/metrics, unsupported skills not in the resume, and ungrounded evidence quotes. Loops back to Coach **at most 2 times** (`MAX_REVIEW_RETRIES=2`), then drops any still-rejected bullets.
6. **Human Approval Gate** ([app/agents/approval.py](app/agents/approval.py)): Pauses execution via LangGraph `interrupt()` and saves **only** explicitly approved bullets after `Command(resume=...)`.

---

## Scoring Formula (Deterministic Python)

The LLM **never** guesses the match score. It is computed in [app/scoring.py](app/scoring.py):

- Default weights: **`REQUIRED_WEIGHT = 0.75`**, **`PREFERRED_WEIGHT = 0.25`**
  - If no preferred skills are present: reweighted to `1.00 / 0.00`
  - If no required skills are present: reweighted to `0.00 / 1.00`
  - If neither is present: score is `0.0`
- Skill credit:
  - `matched` (exact or alias verified verbatim in resume line): **`1.0`**
  - `partial` (adjacent skill cluster / semantic RAG verified evidence): **`0.5`**
  - `missing` (no verified evidence): **`0.0`**
- Formula:
  ```text
  required_ratio  = sum(credit for s in required)  / len(required)
  preferred_ratio = sum(credit for s in preferred) / len(preferred)
  match_score     = round(100 * (w_req * required_ratio + w_pref * preferred_ratio), 1)
  ```

---

## Folder Structure

```text
.
├── app/
│   ├── config.py              # Pydantic Settings reading .env
│   ├── schemas.py             # Shared Pydantic v2 schemas
│   ├── skills_catalog.py      # Canonical skills, aliases, boundary-safe regexes
│   ├── pdf_parser.py          # Hardened PDF parser (empty/corrupt/encrypted/scanned)
│   ├── security.py            # Prompt-injection detection & XML data fencing
│   ├── llm.py                 # Swappable LLM factory (Ollama/OpenAI/Anthropic/Gemini)
│   ├── rag.py                 # ChromaDB dual-doc RAG (+ SQLite/NumPy Windows fallback)
│   ├── scoring.py             # Deterministic Python score formula
│   ├── storage.py             # Approved-bullets persistence & JSONL telemetry logs
│   ├── agents/                # Router, Parser, Matcher, Coach, Reviewer, Approval
│   ├── graph.py               # LangGraph StateGraph + InMemorySaver
│   └── api.py                 # FastAPI backend server
├── ui/
│   └── streamlit_app.py       # Streamlit web UI with HITL approval controls
├── samples/
│   ├── sample_resume.pdf      # Fictional text-selectable PDF resume
│   ├── sample_resume.txt      # Source text for sample resume
│   └── sample_internship.txt  # Fictional AI Backend Intern description
├── scripts/
│   └── generate_samples.py    # Generates samples/sample_resume.pdf via fpdf2
├── eval/
│   ├── eval_cases.json        # 30 diverse benchmark & adversarial test cases
│   ├── run_eval.py            # Evaluation runner measuring real metrics
│   └── results.json           # Generated real measured results
├── tests/                     # 21 pytest unit & integration tests
├── .env.example
├── .gitignore
├── .dockerignore
├── .github/
│   └── workflows/
│       └── ci.yml           # Automated pytest + 30-case eval GitHub Actions CI
├── LICENSE                  # MIT License
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start (Fresh Setup)

### 1. Create Python 3.11 virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
uv venv --python 3.11 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
*(Or with standard Python 3.11: `python -m venv .venv` → `.venv\Scripts\Activate.ps1` → `pip install -r requirements.txt`.)*

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env`

```powershell
Copy-Item .env.example .env   # macOS/Linux: cp .env.example .env
```

Default provider is **Ollama (free, local)**. Ensure Ollama is running and pull a model:
```bash
ollama serve
ollama pull llama3.2
```
To switch to a cloud provider, change `LLM_PROVIDER` in `.env`, uncomment the matching package in `requirements.txt`, install it, and set its API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GOOGLE_API_KEY`).

### 3. Generate the sample PDF

```bash
python scripts/generate_samples.py
```

### 4. Start the FastAPI backend (Terminal 1)

```bash
uvicorn app.api:app --reload --port 8000
```
Health check: `http://127.0.0.1:8000/health` · Interactive docs: `http://127.0.0.1:8000/docs`

### 5. Start the Streamlit UI (Terminal 2)

```bash
streamlit run ui/streamlit_app.py --server.port 8501
```
Open `http://localhost:8501`, check **"Use fictional sample resume & internship description"**, and click **Analyze Match**.

---

## Running with Docker

```bash
docker compose up --build
```
- FastAPI API: `http://localhost:8000`
- Streamlit UI: `http://localhost:8501`

*(Note: When running Ollama on the host machine, `docker-compose.yml` points to `http://host.docker.internal:11434`.)*

---

## Tests & 30-Case Evaluation

### Run unit & integration tests
```bash
pytest -v
```
**Observed local result:** `21 passed in 8.44s` (Python 3.11.15 on Windows AMD64).

### Run the 30-case evaluation suite
```bash
python eval/run_eval.py --mode deterministic
# With a live Ollama server running:
python eval/run_eval.py --mode ollama --limit 5
```

### Real Measured Results (`eval/results.json`, `--mode deterministic`)

| Metric | Measured Result |
| --- | --- |
| Cases evaluated | `30` |
| Skill extraction F1 (overall) | **`1.0000`** (`P=1.0000`, `R=1.0000`) |
| Skill extraction F1 (required) | **`1.0000`** |
| Skill extraction F1 (preferred) | **`1.0000`** |
| Evidence quote grounding accuracy | **`1.0000`** (`206 / 206` quotes verbatim in resume) |
| Generated unsupported claim rate | **`0.0000`** (`0 / 32` bullets) |
| Reviewer probe catch rate (injected hallucinations) | **`1.0000`** (`30 / 30` caught) |
| Prompt-injection detection rate | **`1.0000`** (`3 / 3` adversarial cases blocked) |
| Score band accuracy | **`1.0000`** (`30 / 30`) |
| Latency (mean / p50 / p95) | **`90.31 ms` / `88.52 ms` / `123.73 ms`** |
| Total cost (USD) | **`$0.000000`** |

> **Important evaluation caveat:** The numbers above come from the deterministic catalog + vector-RAG baseline (`mode="deterministic"`), which is aligned with canonical tech/data/ML/DevOps skills in `app/skills_catalog.py`. Live LLM evaluation (`--mode ollama`) was **not executed in this session** because the local Ollama server was stopped (`OLLAMA_NOT_RUNNING`).

### Sample PDF End-to-End Smoke Test
Running `samples/sample_resume.pdf` against `samples/sample_internship.txt` via `POST /analyze` returned:
- HTTP `200`, `status: "awaiting_approval"`
- Deterministic match score: **`80.1 / 100`**
- `12` matched skills, `5` pending bullet rewrites, `4` learning plan weeks, `10` interview questions, `review_report.approved: True`

---

## Screenshot Instructions

To capture clean screenshots for a portfolio or submission:
1. Start FastAPI (`uvicorn app.api:app --port 8000`) and Streamlit (`streamlit run ui/streamlit_app.py --port 8501`).
2. Check **"Use fictional sample resume & internship description"**, select `deterministic` (or `llm` with Ollama running), and click **Analyze Match**.
3. Capture:
   - `docs/match_overview.png` — Hero score card + **Match & Evidence** tab showing quoted resume lines.
   - `docs/hitl_approval.png` — **Resume Bullets (Approve)** tab before clicking Save (shows Human-in-the-Loop gate).
   - `docs/learning_plan.png` — **4-Week Learning Plan** and **10 Interview Questions** tabs.
   - `docs/reviewer_logs.png` — **Reviewer & Cost Logs** tab showing zero unsupported claims and per-step latency/cost.

---

## Security Practices

- **Secrets management:** API keys live exclusively in `.env` (gitignored); `.env.example` holds empty placeholders only.
- **Prompt-injection defense:** Resume and JD text are treated strictly as untrusted data inside `<resume_data>` / `<job_description_data>` tags; embedded closing tags are escaped; hijack lines are flagged in `security_flags` and stripped before parsing.
- **PDF hardening:** Rejects empty files, non-PDF headers, corrupted PDFs, password-protected PDFs, blank PDFs, scanned/image-only PDFs, and oversized uploads (`> MAX_PDF_SIZE_MB`).
- **Truthfulness enforcement:** The Reviewer rejects invented numbers/percentages, unmentioned skills, and non-verbatim quotes, with bounded retries (`<= 2`).

---

## Known Limitations

- **Native ChromaDB on Windows without VC++ Redistributable:** On the build machine, `C:\Windows\System32` lacked `vcruntime140_1.dll` and `msvcp140_1.dll`, which causes native `chromadb`/`hnswlib`/`onnxruntime` C++ extensions to crash with an access violation. AxiomForge detects this automatically and transparently switches to its persistent `SQLite + NumPy` cosine vector store (`GET /health` reports `vector_backend`). Install **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (`winget install Microsoft.VCRedist.2015+.x64`) or run inside Docker/Linux to enable native `ChromaDB` automatically.
- **Ollama live benchmark not executed inside sandbox:** `gemma4:latest` is installed and Ollama runs locally, but the build sandbox proxy blocked outbound HTTP to port `11434` (`403 Port 11434 not allowed for HTTP`). Note that AxiomForge caught this cleanly with bounded retries and transparent `StepLog` warnings. From your own terminal, run `python eval/run_eval.py --mode ollama --limit 5` (which now explicitly prints `Live LLM steps / fallbacks`).
- **Docker not installed on build machine:** `Dockerfile` and `docker-compose.yml` are included and follow best practices, but `docker compose up --build` could not be executed locally.
- **In-memory LangGraph checkpointer:** Paused HITL `run_id` threads live in `InMemorySaver` and reset if the FastAPI process restarts (approved bullets themselves persist safely on disk in `data/approved_bullets.json`). Swap to `langgraph-checkpoint-sqlite` / Postgres for multi-worker production deployments.
- **Skill catalog coverage:** Unseen niche domain skills outside `app/skills_catalog.py` rely on LLM enrichment in `mode="llm"` (still constrained to appear verbatim in the JD text).
- **Scanned PDFs:** Image-only PDFs are rejected with an actionable message rather than OCR'd locally.
