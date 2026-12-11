# ServiceMate — Office Facilities Desk (Group 108, Variant V01)

BITS Pilani WILP | AIMLCZG521 Conversational AI — Group Assignment 1

## Runtime Compatibility
- **Zero external Python dependencies** (runs on Python 3.10+ standard library, matching BITS Prayogshala VM and macOS/Linux local environments).
- Uses `sqlite3`, `dataclasses`, `json`, `urllib.request`, and `unittest`.

## Project Modules
- `src/servicemate/config.py`: Environment configuration & V01 token budget (`3000` total, `400` response reserve, `2600` max input).
- `src/servicemate/models.py`: Dataclasses and domain validation helpers.
- `src/servicemate/logger.py`: Thread-safe, PII-redacting JSONL execution logger.
- `src/servicemate/db.py`: SQLite persistence and synthetic Office Facilities Desk seed data.
- `src/servicemate/tools.py`: LLM-independent business tools with customer isolation, confirmation gating, idempotency, and read-back verification.
- `src/servicemate/llm_client.py`: Stdlib `OpenAICompatibleClient` + offline `MockLLMClient`.
- `src/servicemate/structured_output.py`: Prompting strategies, strict JSON/domain validation, and repair recovery.
- `src/servicemate/memory.py`: Persistent conversation state, short-term strategies, and consent/update/forget long-term memory.
- `src/servicemate/context_budget.py`: V01 small-context enforcer and per-turn trimming audit.
- `src/servicemate/agent.py`: Custom ReAct loop, deterministic router, and single-pass baseline runner.
- `src/servicemate/cli.py`: Interactive CLI runner.
- `src/servicemate/evaluator.py`: Log-backed evaluation & benchmark runner (`tests/fixed_test_cases.json`, 32 cases).
- `docs/architecture.md` & `docs/traceability.md`: Architecture diagram, ADRs, and Task 1–8 traceability.

## Run Commands (macOS / BITS Prayogshala VM)

Use `./run.sh` (auto-detects `.venv` or system Python 3.10+):

```bash
# 1. Run all unit, integration & 32-case fixed suite tests
./run.sh test

# 2. Run Interactive CLI (add --mock for offline testing without an API key)
./run.sh cli --customer C001 --session s1 --date 2026-12-11
./run.sh cli --mock

# 3. Run evaluation benchmarks & generate unedited JSONL log + JSON summary
./run.sh eval --mock
./run.sh eval --models gemini-3.5-flash-lite,gemini-3.1-flash-lite
```

*(To use a live LLM API, copy `.env.example` to `.env`, set `LLM_API_KEY`, and omit `--mock`.)*
