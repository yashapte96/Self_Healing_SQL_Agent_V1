# Self-Healing SQL Agent

A production-oriented Python agent that answers natural-language questions
over an enterprise SQLite database. It generates SQL with cloud-hosted
open-source LLMs, validates and executes it under strict read-only guardrails,
and — when execution fails — feeds the exact error back to the model to
produce a corrected query. A semantic verifier then checks the SQL actually
answers the question, and a summarizer explains the results in plain
English. The UI keeps multi-turn conversation memory. No local models, no Docker, no external
database servers.

## Problem Statement

Text-to-SQL systems fail in predictable ways: hallucinated column names,
syntax errors, ambiguous schema references. This project demonstrates a
practical agentic pattern — **error-driven self-healing** — where the agent
treats the database engine itself as the oracle: generate → execute → observe
the real error → regenerate with that error as context. Combined with
LangGraph orchestration and defense-in-depth SQL security, it shows how to
build a trustworthy NL2SQL loop without fine-tuning or local GPU infra.

## Architecture

```mermaid
stateDiagram-v2
    [*] --> generate_sql
    generate_sql --> execute_sql: SQL generated (attempt N)
    execute_sql --> should_continue
    should_continue --> END: success / security violation / retries exhausted
    should_continue --> generate_sql: SQLite error & retries remaining
    note right of generate_sql
        Dynamic schema discovery via PRAGMA.
        On retry: previous SQL + exact error are
        injected into the prompt.
    end note
    note right of execute_sql
        Read-only URI + authorizer callback +
        keyword filter + row limit + timeout.
    end note
```

The graph has three logical nodes (`src/graph.py`):

1. **generate_sql** — inspects the live schema (tables, columns, types, FK
   relationships) and calls the LLM with a structured-output contract
   (`SQLGenerationResponse`, validated by Pydantic v2).
2. **execute_sql** — runs the SQL through four independent security layers
   and records the outcome.
3. **should_continue** — routes to `END` on success, security violation, or
   retry exhaustion; otherwise loops back to `generate_sql` with the exact
   error message. Maximum: 1 initial attempt + 3 healing retries = 4
   executions.

## Technology Stack

| Component | Choice |
|---|---|
| Language | Python 3.10+ |
| Orchestration | LangGraph state machine |
| LLM access | OpenAI-compatible APIs (`openai` SDK) |
| Validation | Pydantic v2 |
| Database | SQLite via stdlib `sqlite3` (read-only URI) |
| Config | `python-dotenv` |
| Testing / lint | `pytest`, `ruff` |

## Zero-Local-Model Architecture

All inference happens on cloud-hosted **open-source** models behind
OpenAI-compatible endpoints:

- **Primary — Groq** (`https://api.groq.com/openai/v1`, default
  `openai/gpt-oss-120b`, key: `GROQ_API_KEY`)
- **Fallback — Hugging Face router** (`https://router.huggingface.co/v1`,
  default `deepseek-ai/DeepSeek-V3.2`, key: `HF_TOKEN`)

Models are overridable via `GROQ_MODEL` / `HF_MODEL` env vars. Because
nothing runs locally, the project installs and tests with ~zero compute
requirements — ideal for laptops and CI.

## Provider Fallback

`LLMClient` (`src/llm_client.py`) tries the primary provider first. It falls
back to the secondary provider **only** for retryable failures: HTTP 429,
5xx, connection errors and timeouts. Authentication errors, malformed
requests and invalid application input fail fast — a bad API key will never
silently burn fallback quota. Every generation reports the actual provider
and model used, and all provider attempts are recorded. If both providers
fail, an actionable `AllProvidersFailedError` is raised without exposing
credentials.

## Self-Healing Example

Given *"Show the top 5 customers by purchase value"*, a typical run:

1. **Attempt 1** — model emits `SELECT customer_name, SUM(total) ...`.
   SQLite returns `no such column: customer_name`.
2. **Attempt 2** — the exact error and previous SQL are injected into the
   prompt: *"A previous attempt produced this SQL … It failed with this
   exact SQLite error: no such column: customer_name … Generate a corrected
   query."* The model joins `orders` → `customers` correctly.
3. The corrected query executes and results are returned, with
   `healed: true` and both attempts preserved in `attempt_history`.

## SQL Security Mechanisms

Defense in depth — no single layer is trusted alone:

1. **Keyword pre-filter** — rejects write keywords (`INSERT`, `UPDATE`,
   `DELETE`, `DROP`, `ALTER`, `CREATE`, `PRAGMA`, `ATTACH`, …) and requires
   the statement to start with `SELECT` or `WITH`.
2. **Single-statement check** — semicolon-separated multi-statements rejected.
3. **Read-only URI** — `sqlite3.connect("file:…?mode=ro", uri=True)`; the OS
   file itself is opened read-only.
4. **Authorizer callback** — SQLite's `set_authorizer` whitelists only
   `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION` and `SQLITE_RECURSIVE`;
   every other action (writes, schema changes, attach, pragma) is denied at
   the engine level. Regex is *not* the boundary.
5. **Query timeout** — a progress handler aborts queries exceeding
   `QUERY_TIMEOUT_SECONDS`.
6. **Row limit** — results are capped at `MAX_RESULT_ROWS` with a
   `truncated` flag.

Security violations terminate the graph immediately — the LLM is never
asked to "bypass" a policy violation, only to fix genuine execution errors.

## Multi-Engine & Write Support

The agent accepts either a **SQLite file path** or a **SQLAlchemy
connection URL** (PostgreSQL, MySQL, SQL Server, etc. — drivers are
included in `requirements.txt`), **or a SQL Server OLE DB connection
string** (converted automatically to `mssql+pyodbc`):

```
--db-path postgresql+psycopg2://user:pass@host:5432/mydb
--db-path "Provider=SQLOLEDB.1;Data Source=HOST\INSTANCE;Initial Catalog=DB;Integrated Security=SSPI"
```

**Read/write policy:** every target is read-only by default. Targets listed
in `RW_ALLOWED_TARGETS` (comma-separated paths/URLs) may execute
**any single SQL statement** — `INSERT`/`UPDATE`/`DELETE`, `CREATE TABLE`,
and dangerous operations like `DROP`, `ALTER`, `CREATE INDEX/VIEW`,
`TRUNCATE`, `PRAGMA`, `ATTACH` — but only after the human explicitly
confirms the exact SQL (CLI prompt, UI Confirm button, or the "Allow
writes" checkbox + `RW_ALLOWED_TARGETS` whitelist). Multi-statement
scripts are never permitted. For
remote engines, read-only is enforced at the application layer; use a
SELECT-only database role for hard guarantees.

## Repository Structure

```
self-healing-sql-agent/
├── .env.example            # credential & tuning template (no secrets)
├── .github/workflows/ci.yml
├── benchmarks/
│   ├── run_eval.py         # 15-question benchmark (mock + live modes)
│   └── report.md           # last generated report
├── data/
│   ├── seed_db.py          # deterministic synthetic enterprise DB
│   └── enterprise.db       # generated (git-ignored)
├── src/
│   ├── __init__.py
│   ├── db.py               # DB backends (SQLite + SQLAlchemy), RW whitelist
│   ├── llm_client.py       # provider abstraction + fallback
│   ├── schemas.py          # Pydantic models + AgentState
│   ├── graph.py            # LangGraph state machine + SQL guardrails
│   └── main.py             # CLI
├── tests/
│   └── test_agent.py       # 26 tests, fully mocked LLM
├── ui/
│   └── app.py              # Streamlit web UI (chat-style query runner)
├── pyproject.toml          # ruff + pytest config
└── requirements.txt        # pinned deps
```

## Installation & Configuration

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # fill in GROQ_API_KEY and/or HF_TOKEN
```

At least one provider key is required for live queries; tests and the mock
benchmark run without any keys.

## Quickstart

```bash
# 1. Generate the synthetic database (deterministic, ~300 rows)
python data/seed_db.py

# 2. Ask a question
python -m src.main \
  --query "Show the top 5 customers by purchase value" \
  --provider groq
```

The CLI prints the question, provider actually used, generated SQL,
reasoning, attempt count, whether self-healing occurred, a formatted result
table and total latency.

Other options: `--db-path`, `--max-retries` (0–3), `--provider
huggingface`, `-v` for debug logs.

### Web UI (Streamlit)

```bash
python app.py
# or equivalently:
streamlit run ui/app.py
```

Provides a sidebar for provider/DB/retry configuration, a question box,
and displays the generated SQL, reasoning, attempt count, self-healing
status, an attempt-history expander and a formatted results table.

## Testing

```bash
ruff check .
pytest
```

26 tests cover: valid first-attempt execution, DROP/DELETE/UPDATE/multi-
statement/PRAGMA/ATTACH rejection, read-only CTEs, schema discovery, invalid
LLM structured output, provider fallback (incl. no-fallback on auth errors),
missing database handling, retry-limit enforcement, exact error propagation
between attempts, and a full self-healing recovery scenario. No real API
calls are made — the LLM is mocked throughout.

## Benchmark Methodology

`benchmarks/run_eval.py` runs 15 predefined questions spanning basic
SELECTs, filtering, sorting, aggregation, GROUP BY/HAVING, date filters,
NULL handling, JOINs and multi-table analytics.

- **Accuracy is data-verified**: the agent's returned rows are compared
  (order-insensitive multiset comparison) against ground-truth SQL executed
  on the same database — not merely "did the SQL run".
- **`--mode mock`**: a scripted LLM emits ground-truth SQL; three questions
  intentionally emit a broken first attempt to exercise healing.
  Deterministic, offline, CI-friendly.
- **`--mode live`**: real provider calls; requires API keys.

### Measured Results

The following are **actually measured** mock-mode results
(`python benchmarks/run_eval.py --mode mock`, deterministic seed DB):

| Metric | Value |
|---|---|
| First-Pass Accuracy | 12/15 (80.0%) |
| Post-Healing Accuracy | 15/15 (100.0%) |
| Healing Success Rate | 3/3 (100.0%) |
| Average Latency | ~0.01s/query (mock — no network) |
| Total Failed Queries | 0 |

> Mock-mode latency is meaningless for model performance — it measures only
> pipeline overhead. Live-mode scores depend entirely on the chosen model
> and have **not** been measured without API credentials; run
> `python benchmarks/run_eval.py --mode live --provider groq` to obtain real
> numbers.

## Limitations & Future Work

- SQLite-only; the executor assumes a single-file embedded DB.
- The keyword pre-filter is deliberately conservative (it can reject benign
  queries containing words like `create` inside string literals); the
  authorizer remains the real security boundary.
- Query timeout uses SQLite's progress handler (cooperative abort), not a
  hard wall-clock kill.
- No semantic result verification — a syntactically valid but semantically
  wrong query that returns *a* result set is not detected by the agent
  itself (the benchmark harness does compare against ground truth).
- Future: multi-turn conversations, result summarization, query-result
  caching, support for additional providers (e.g. OpenRouter, Together),
  and a schema-snapshot diffing layer for evolving databases.

## Engineering Concepts Demonstrated

Agentic loop design, dynamic context engineering (schema injection),
structured-output validation, provider abstraction with circuit-breaker-style
fallback, conditional-graph orchestration, defense-in-depth security,
deterministic test fixtures, and honest benchmarking methodology.
