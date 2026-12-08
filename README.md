# Multi-Agent RAG

A multi-agent retrieval-augmented generation system built with FastAPI, LangGraph and
Postgres + pgvector. A question is classified, decomposed into per-domain sub-questions,
answered by domain agents from their own knowledge bases, and synthesised into one answer
with numbered, verified citations.

```
question -> classify -> [technical agent | business agent | compliance agent] -> synthesize -> answer
              |                       (retrieve -> grade -> generate)
              +-> out of scope: fixed reply, no LLM call
```

## Status

| Component | State |
|---|---|
| Query classifier (routing, decomposition, complexity) | done |
| Dynamic retrieval strategy | done |
| Vector store manager (dense, keyword, hybrid search) | done |
| Technical domain agent | done |
| Orchestrator, synthesis with checked citations, `POST /query` | done |
| Business and compliance knowledge bases and agents, run in parallel with a time limit each | done |
| Confidence scoring, conflict detection and resolution, escalation tickets | done |
| Knowledge updates: add, replace, retire, delete documents (API and `kb` command) | done |
| Query log, feedback with credit assignment, learned weights, `GET /metrics` | done |
| Demo notebook (scenarios, partial failure, conflicts, gaps, updates, learning) | done |
| Architecture document | planned |

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker (for Postgres + pgvector) and an
OpenAI API key. Developed on macOS.

```bash
uv sync                      # create .venv and install locked dependencies
cp .env.example .env         # add OPENAI_API_KEY and the model ids (see below)
uv run poe up                # start Postgres + pgvector on host port 5433
uv run poe check             # smoke test; lists the models your key can use
uv run poe seed              # embed data/ and load it into Postgres
uv run poe dev               # API on http://localhost:8000 (docs at /docs)
```

Model ids are configuration, not code: set `LLM_PRIMARY_MODEL`, `LLM_FALLBACK_MODEL` and
optionally `LLM_CLASSIFIER_MODEL` in `.env` (`poe check` prints what your key can use).
`EMBEDDING_MODEL` defaults to `text-embedding-3-large`, shortened to 1536 dimensions.

## Try it

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "How do I roll back a microservice release?", "debug": true}'
```

The response holds the answer with `[n]` markers, the matching `citations` (document, version,
section, snippet), the status of every domain consulted, and a `query_id` that also appears in
the logs and the `X-Query-ID` header. A question that needs several domains starts their
agents at the same time; a domain that fails or runs over `AGENT_TIMEOUT_S` shows up in
`domains` as `error` or `timeout` and the answer says which part is missing. Domains left out
of `ENABLED_DOMAINS` (comma separated) are reported as `unavailable`. `citations_used` per
domain tells how many of the cited sources it contributed.

Every response also has `confidence` (score, level and the reasons per domain), `conflicts`
(sources that disagree, which one was preferred and why) and `escalation` (parts the system
could not confirm, with a ticket id and a contact). Parts with low confidence are left out of
the text. Other endpoints:

| Endpoint | What it does |
|---|---|
| `POST /documents`, `GET /documents`, `GET /documents/{id}`, `POST /documents/{id}/retire`, `DELETE /documents/{id}`, `GET /chunks/{id}` | manage documents; writes need `X-Admin-Key` when `ADMIN_API_KEY` is set |
| `POST /feedback` | rate an answer, judge single domains, report a missing domain |
| `GET /metrics?since=24h\|7d\|all` | performance per agent and overall, from the query log |

## Commands

| Command | What it does |
|---|---|
| `uv run poe dev` | API with auto-reload |
| `uv run poe check-all` | every offline gate: lint, format check, mypy, import layers, tests with a coverage floor |
| `uv run poe test` | offline tests (no Docker, key or network needed) |
| `uv run poe test-int` / `test-live` | integration tests (Postgres) / one real-model smoke test (key, spends tokens) |
| `uv run poe lint` / `fmt` | ruff check / format |
| `uv run poe up` / `down` / `reset-db` | start / stop Postgres / **delete its data** |
| `uv run poe seed` | idempotently ingest `data/` (`--dry-run`, `--domain`, `--prune`); unchanged files cost nothing |
| `uv run python scripts/kb.py ...` | add, list, show, retire, delete documents and prune old query logs |
| `uv run poe calibrate` | run the labelled calibration questions and print the confidence threshold grid (spends tokens) |
| `uv run poe check` | verify settings, Postgres, chat and embedding models |
| `uv run poe notebook` | execute `notebooks/demo.ipynb` headless, in place (needs a seeded database and a key; the committed file has no outputs) |
| `uv run poe eval-routing` | score the classifier on `data/probes/routing.yaml` (~27 LLM calls) |
| `uv run poe studio` | LangGraph Studio dev server (optional LangSmith key in `.env`) |
| `uv run python scripts/search.py "query"` | compare dense, keyword and hybrid search |
| `uv run python scripts/ask.py "query" [--debug] [--json]` | ask the whole system: answer, citations, per-domain status and latency, total time against the sum of the agents' times |
| `uv run python scripts/eval_probes.py` | hit@5 of the hand-written retrieval probes per domain (needs `poe seed`) |

`GET /health` reports Postgres and pgvector (`?deep=true` also checks OpenAI).

## Layout

| Path | Responsibility |
|---|---|
| `rag_system/wiring.py` | composition root: the only module that reads settings to build models, the store and the orchestrator |
| `rag_system/domains.py` | per-domain configuration (description, prompt, retrieval bonus) |
| `rag_system/errors.py` | typed domain exceptions with a stable `code` and HTTP status |
| `rag_system/query_classifier.py` | scope check, routing and decomposition in one structured LLM call, validated by code, with an all-domains fallback |
| `rag_system/retrieval_strategy.py` | maps complexity, domain and identifiers to `k`, `fetch_k` and retry count |
| `rag_system/domain_agents.py` | LangGraph agent factory: retrieve, grade, optional widened retry, generate, finalize |
| `rag_system/vector_store.py` | `VectorStoreManager` interface and the async Postgres/pgvector implementation |
| `rag_system/orchestrator.py` | the graph from question to answer and the `Orchestrator.run` entry point |
| `rag_system/assessment.py` | the `assess` step: conflict detection, resolution, confidence and escalation, each contained |
| `rag_system/confidence.py`, `conflict_resolution.py`, `escalation.py` | the pure scoring, resolving and ticket-deciding code |
| `rag_system/knowledge_base.py`, `seeding.py`, `kb_cli.py` | the one service that writes documents, and its two front ends |
| `rag_system/feedback.py`, `learning.py`, `log_store.py`, `query_log.py` | feedback, credit assignment, weights, the query log and metrics |
| `rag_system/synthesis.py` | numbered citations assigned by code, LLM-written text, marker verification |
| `rag_system/schemas.py` | the agent communication protocol and API response models |
| `rag_system/ingestion.py` | front matter parsing, header-aware chunking, bounded concurrent ingestion |
| `rag_system/api/` | FastAPI app, routes, uniform error handling, request ids |
| `rag_system/demo.py`, `notebooks/demo.ipynb` | display helpers and the demo notebook, which calls `wiring` directly |
| `data/` | synthetic documents (`technical/`, `business/`, `compliance/`), labelled routing probes and hand-written retrieval probes (`probes/`) |
| `tests/` | `unit`, `flow` (graph paths on scripted models), `contract` (every store implementation), `integration` (Postgres), `live` (real models); snapshots in `tests/snapshots/` |

## Development

Quality gates, all run by `uv run poe check-all` (and by CI on every push):

| Gate | Tool | Enforces |
|---|---|---|
| lint, docstrings | `ruff check` | style, bug patterns, security, async, google docstrings |
| format | `ruff format --check` | one formatting |
| types | `mypy` (strict, pydantic plugin) | full annotations on `rag_system`, `scripts` and `tests` |
| import layers | `lint-imports` | `api > wiring > orchestrator > agents > strategy > stores > models`; only `wiring`, `llm`, `health` and the API touch settings or build models |
| tests | `pytest` offline layers | 85% coverage floor |

Test layers: `tests/unit` (pure logic with fakes), `tests/flow` (the real graphs on scripted
models; a case is a few lines of data in `tests/flow/cases.py`), `tests/contract` (one suite
that every `VectorStoreManager` must pass, plus the OpenAPI snapshot), `tests/integration`
(needs `uv run poe up`), `tests/live` (needs `REAL_OPENAI_API_KEY`). Prompt and OpenAPI
snapshots live in `tests/snapshots/`; after an intended change run
`UPDATE_SNAPSHOTS=1 uv run pytest tests/unit/test_prompt_snapshots.py tests/contract/test_openapi_snapshot.py`
and review the diff.

Optional pre-commit hooks (ruff, mypy, import layers): `uv run pre-commit install`.

## Design decisions

- **The LLM writes words; code computes numbers and checks references.** Agents return
  typed `DomainAnswer`s; citations are built from chunk metadata, ids the model was never
  shown are dropped and counted, and confidence signals are measured, never self-reported.
  The synthesizer numbers sources before the LLM runs and removes any marker it invents.
- **Explicit graphs, not free-running agents.** Code fixes the steps, so cost is bounded,
  every branch is unit-testable and each run can be followed in Studio.
- **Domains derive from sub-questions.** The classifier returns one sub-question per domain
  and no separate domain list, so the two cannot contradict each other.
- **Retrieval parameters come from code.** The LLM only labels complexity; a small table plus
  domain and identifier rules set `k` and `fetch_k`, which makes the choice testable.
- **Own hybrid search on Postgres.** Dense (cosine) and full-text legs run concurrently and
  are fused with Reciprocal Rank Fusion. Keyword queries are OR-joined, because the default
  AND semantics find nothing for a natural-language question. Raw cosine similarity is kept
  on every hit, since fused scores cannot be thresholded. A document and its chunks are
  written in one transaction. The `VectorStoreManager` interface allows another backend.
- **Parallel agents, static nodes.** The routing edge returns the list of agent nodes, so the
  domains a question needs run concurrently; there is exactly one sub-question per domain,
  so named nodes are enough (`Send` would be for a dynamic number of branches). Each agent
  runs under `asyncio.timeout`, and cancellation (the request limit) is never swallowed.
  The connection pool is sized for the fan-out (`db_pool_max_size >= 2 x agents x requests`).
- **Failures are contained.** A failing agent becomes `status="error"` and a partial answer;
  a failing classifier routes to every domain; a failing synthesizer concatenates findings.
  Only when every needed domain fails does the API answer 503.
- **Async throughout.** Async psycopg pool, `asyncio.gather` for concurrent search legs,
  `TaskGroup` with a semaphore for ingestion, `asyncio.timeout` for the request limit.
- **Resilient model access.** One module builds models: primary, same-provider fallback and
  an optional second provider; structured output is applied to each model before chaining.
- **Prompt-injection posture.** Retrieved chunks and the user's question are delimited and
  declared data, not instructions. This lowers the risk but does not remove it.

## Known limitations

- Contradicting sources are not detected yet; the synthesis prompt only asks the model to
  state both sides when findings disagree.
- Reasoning models make a full answer take 10 to 15 seconds (four sequential LLM calls).
- Routing quality is measured on a small labelled set (`poe eval-routing`), not a benchmark.
- Documents are synthetic.
