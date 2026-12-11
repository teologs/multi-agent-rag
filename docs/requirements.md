# Requirements: where each line of the assignment is met

This page maps every line of the assignment's technical task to the code that meets it, the tests
that prove it, the notebook section that shows it, the document that explains it and, in one
sentence, how it is done. The assignment's second task (the systems design) is out of scope by
agreement and is not part of this repository.

Paths are relative to `rag_system/` for modules and to `tests/` for tests. "Notebook" means a
section of `notebooks/demo.ipynb` (also readable without running anything in
[demo.html](demo.html)): 1 Setup, 2 Reset, 3 Architecture, 4 The three assignment questions,
5 Under the hood, 6 Conflict resolution, 7 Low confidence and escalation, 8 Fault injection,
9 Edge cases and security, 10 Knowledge updates, 11 Learning and monitoring, 11a RAG strategies
compared, 12 Quality numbers, 13 Limitations. "Architecture" is
[architecture.md](architecture.md) and "Decisions" is [decisions.md](decisions.md).

## The objective

| The assignment says | Where | How |
|---|---|---|
| "A simulated multi-agent RAG system using synthetic data and mock knowledge domains" | `data/` (42 documents: 16 technical, 12 business, 14 compliance), `domains.py`; `test_corpus.py` | The corpus is a fictional company's documents with front matter (id, version, authority, effective date), cross-references between documents and planted traps: a wiki page against an official policy, an old and a new version, scope look-alikes that are not conflicts. Notebook 1 lists them. |
| "Intelligent query routing and agent coordination" | `query_classifier.py`, `orchestrator.py`; `test_query_classifier.py`, `flow/test_flows.py` | One classifier call decides scope and routes, a no-model routing guard adds a domain the classifier missed; the orchestrator graph runs the needed agents in parallel and assesses and merges their answers. Notebook 4 and 5. |

## Core requirements: system architecture

| The assignment says | Modules | Tests | Notebook | Docs | How |
|---|---|---|---|---|---|
| **Query Classifier Agent**: "analyzes incoming queries using NLP to determine which domain(s) are needed" | `query_classifier.py`, `prompts.py` | `unit/test_query_classifier.py`, `unit/test_prompt_snapshots.py`, `poe eval-routing` | 4, 5 | Architecture 1; Decisions: explicit graphs | One structured-output model call decides whether the question is in scope, writes one sub-question per needed domain and labels its complexity; code validates the result and, if the model fails, asks every domain. |
| **Domain-Specific RAG Agents**: "three specialized agents, each with their own knowledge base and retrieval capabilities" | `domain_agents.py`, `domains.py`, `vector_store.py` | `unit/test_domain_agent.py`, `flow/test_flows.py`, `integration/test_vector_store.py` | 4, 5 | Architecture 1, 3; [RAG strategies](rag-strategies.md) | One agent graph is built three times from three `DomainConfig` values; each has its own chunk table, prompt, escalation contact and retrieval bonus, and runs retrieve, grade, widen, generate, finalise. |
| **Orchestrator Agent**: "coordinates multiple agents and synthesizes their responses into a coherent answer" | `orchestrator.py`, `assessment.py`, `synthesis.py` | `unit/test_orchestrator.py`, `unit/test_agent_containment.py`, `flow/test_flows.py`, `integration/test_fan_out.py` | 3, 4, 8 | Architecture 2; Decisions: static parallel nodes, containment | A LangGraph graph classifies, fans out to the named agent nodes at once, assesses (confidence, conflicts, escalation) and synthesises; each agent has its own time limit and a failure becomes a status. |
| **Vector Store Manager**: "handles document embeddings and similarity search" | `vector_store.py`, `ingestion.py`, `knowledge_base.py` | `contract/test_vector_store_contract.py`, `contract/test_replace_document_pg.py`, `integration/test_vector_store.py`, `unit/test_vector_store.py` | 5, 10 | Architecture 4, 5; Decisions: storage and retrieval | A `VectorStoreManager` interface with a Postgres and pgvector implementation: it embeds chunks, runs dense and keyword search together, fuses them by RRF and keeps documents versioned; one contract suite runs against the in-memory and the Postgres store. |

## Core requirements: technical implementation

| The assignment says | Modules | Tests | Notebook | Docs | How |
|---|---|---|---|---|---|
| **Agent Communication Protocol**: "design how agents share context and partial results" | `schemas.py` (`DomainAnswer`, `Claim`, `Citation`), `orchestrator.py` (state with a reducer) | `unit/test_domain_agent.py`, `unit/test_schemas.py`, `contract/test_openapi_snapshot.py` | 5 | Architecture 3; Decisions: typed messages | Agents never exchange prose: each returns a typed `DomainAnswer` (status, claims with structured citations, measured signals, timing) which parallel agents append to the orchestrator's state. |
| **Query Decomposition**: "break complex questions into domain-specific sub-queries" | `query_classifier.py` (`Classification`, `validate_classification`), `routing_guard.py` | `unit/test_query_classifier.py`, `unit/test_routing_guard.py`, `flow/test_routing_guard_flows.py`, `test_scenarios.py` | 5, 6 | Architecture 1, 2a; Decisions: routing guard | The same classifier call writes one self-contained sub-question per domain in that domain's vocabulary, and code keeps at most one per domain; each agent searches with its own sub-question. A deterministic routing guard then adds any domain the classifier left out but whose best chunk is close to the question, as a secondary domain trusted at 0.8 (`poe calibrate-guard` measures the bar). |
| **Dynamic Retrieval Strategy**: "adjust search parameters based on query complexity and domain" | `retrieval_strategy.py`, `strategies/` | `unit/test_retrieval_strategy.py`, `unit/test_strategies.py`, `flow/test_pipeline_flows.py` | 5, 11a | Architecture 2; [RAG strategies](rag-strategies.md) | The model only labels the complexity; a table in code maps the label, the domain and exact identifiers in the question to `k`, `fetch_k` and the retry budget, and the widened retry doubles them. |
| **Result Synthesis**: "combine outputs from multiple agents into a unified response" | `synthesis.py` | `unit/test_synthesis.py`, `flow/test_flows.py` | 4, 5 | Architecture 1; Decisions: words and numbers | Code numbers the sources across domains before the model writes, tells it which side of a conflict to prefer, and afterwards removes every marker that matches no source; if the model fails the findings are concatenated with their citations. |
| **Basic Learning Mechanism**: "simulate feedback and weight adjustments" | `feedback.py`, `learning.py`, `review.py`, `review_store.py`, `log_store.py`, `query_log.py`, `api/routes_feedback.py`, `scripts/review.py` | `unit/test_feedback.py`, `unit/test_learning.py`, `unit/test_review.py`, `contract/test_learning_contract.py`, `flow/test_learning_flows.py`, `unit/test_api_feedback.py`, `integration/test_metrics.py` | 6.2 (the effect of a document weight the review would write) and 11 (a before-and-after trust case); the web page | Architecture 6a; Decisions: learning | A user rates an answer and on a thumbs-down flags a numbered source or the answer. `incorrect` on a source moves only that document's reliability weight (an exponential moving average within 0.2 to 1.0); every other flag, a rating and a comment are recorded. An offline review reads the recorded feedback with the logged trace, names the failed stage, and proposes a weight step for a wrong document or an unfaithful domain only when two reports agree; a what-if replay shows the effect, and applying writes an audit row. Every number is in one `LearningPolicy`. What is learned is trust: feedback never changes routing (see the routing guard under Query Decomposition). |

## Core requirements: advanced features

| The assignment says | Modules | Tests | Notebook | Docs | How |
|---|---|---|---|---|---|
| **Conflict Resolution**: "handle contradictory information from different sources using confidence scoring" | `conflicts.py`, `conflict_resolution.py`, `confidence.py`, `escalation.py` | `unit/test_conflicts.py`, `unit/test_conflict_resolution.py`, `unit/test_confidence.py`, `unit/test_escalation.py`, `poe calibrate` | 6, 7 | Architecture 6; Decisions: words and numbers | A model detects contradictions between claims of different documents; code scores each side as authority x domain precedence x recency x retrieval strength x the domain's and the document's learned weights, prefers a clear winner, leaves close scores unresolved and escalates two official documents that disagree. |
| **Citation Tracking**: "maintain traceability from answers back to source documents" | `domain_agents.py`, `synthesis.py`, `api/routes_documents.py` (`GET /chunks/{id}`) | `unit/test_synthesis.py`, `unit/test_domain_agent.py`, `flow/test_knowledge_updates.py`, `unit/test_api_documents.py` | 4, 5, 10; the web page opens each source's text | Architecture 3; Decisions: words and numbers | The model cites aliases of the chunks it was shown; code rebuilds each citation from the database row (document, version, section, snippet), drops what was not shown, and `GET /chunks/{id}` opens the exact chunk, even of a retired version. |
| **Knowledge Updates**: "simulate adding new documents and updating the knowledge base" | `knowledge_base.py`, `vector_store.py`, `kb_cli.py`, `api/routes_documents.py` | `unit/test_knowledge_base.py`, `contract/test_replace_document_pg.py`, `flow/test_knowledge_updates.py`, `unit/test_api_documents.py` | 9.5, 10 | Architecture 4; Decisions: versioned documents | Documents are versioned: an update embeds first, then in one transaction under a per-document lock inserts the new version and retires the old one; the same content again is detected by hash and costs nothing. |
| **Performance Monitoring**: "track agent performance and query success rates" | `usage.py`, `query_log.py`, `log_store.py`, `health.py`, `utils.py` and `api/main.py` (logs), `GET /metrics`, `GET /health` | `integration/test_metrics.py`, `unit/test_usage.py`, `unit/test_health.py`, `unit/test_utils.py`, `unit/test_api_ui.py` (access line), `flow/test_learning_flows.py` | 11 | Architecture 4, 6a | Every query is logged with per-domain status, latency, confidence, tokens per model and HTTP status; `/metrics` aggregates answered, no-evidence, error and timeout rates, escalations, percentiles, feedback and fallback-model use. Every request also writes one access log line (method, path, status, duration, request id), as text or as JSON for a log platform (`LOG_FORMAT=json`). |

## Core requirements: code quality and documentation

| The assignment says | Evidence | How |
|---|---|---|
| "Clean, well-structured code with appropriate classes and methods" | `pyproject.toml` (the import layers and `ruff`, `mypy --strict` settings), `wiring.py`, `test_wiring.py`; [Architecture 10](architecture.md#10-solid-and-the-patterns-used) | One module per responsibility, narrow `Protocol` interfaces between layers and one composition root (`wiring.py`); the import rules are enforced by `import-linter`, so a lower layer cannot reach up. |
| "Comprehensive docstrings and comments" | every module's docstring; the `D` rules of `ruff` in `pyproject.toml` | Modules start with a docstring that states their job and rules (the scoring tables in `conflict_resolution.py`, the credit table in `learning.py`); public functions state their edge cases; comments say why. The linter fails a missing docstring. |
| "Demonstration of system capabilities with example queries" | `notebooks/demo.ipynb` (committed with its outputs), `demo.html`, `demo-run.md`, `scripts/ask.py`, the web page | The notebook runs the three example questions, opens one up, resolves conflicts, escalates a gap, injects a failure, updates the knowledge base, learns from feedback and compares RAG strategies; `scripts/check_notebook.py` fails the build if its saved output has an error or a failed scenario. |
| "Error handling and edge case management" | [scenarios.md](scenarios.md) (58 scenarios), `errors.py`, `api/errors.py`, `unit/test_scenario_catalogue.py`, `tests/flow/` | Failures stay inside the part that failed and become a status or a degraded step; every error has one JSON shape with the request id and no internals; each scenario names the code that handles it and the tests that fail without it, and a test checks that those tests exist. Notebook 9 runs them all. |

## Test scenarios

| The assignment's query | Domains | Key documents | Test | Notebook |
|---|---|---|---|---|
| "What's the process for deploying a new microservice and what compliance checks are needed?" | technical, compliance | `TECH-DEP-001`, `SEC-POL-001` | `test_scenarios.py` | 4.1 |
| "How do I troubleshoot API performance issues while following our security policies?" | technical; compliance when the classifier sees the policy part (varies per run on the cheap model) | `TECH-API-001`, `SEC-POL-003` | `test_scenarios.py` | 4.2 |
| "What business approvals are required for implementing a new data processing workflow?" | business | `BIZ-DATA-001` | `test_scenarios.py` | 4.3 |

`test_scenarios.py` runs the real graphs on scripted models over the real corpus and checks, for
each question, that every named domain is asked, the right document is cited and the citation
survives synthesis. `tests/live/test_live_smoke.py` asks one real question with real models.
The notebook runs all three live.

## Submission requirements

| The assignment asks | Where | Note |
|---|---|---|
| `README.md` with overview, setup, demo instructions and design decisions | [README](../README.md) | Overview and diagram; Docker-only quick start; the demo; the key decisions linking to [decisions.md](decisions.md). |
| `requirements.txt` | `requirements.txt` | Generated from `uv.lock` by `uv run poe reqs`; never edited by hand. |
| `rag_system/` with `__init__.py`, `orchestrator.py`, `query_classifier.py`, `domain_agents.py`, `vector_store.py`, `utils.py` | `rag_system/` | All present with those responsibilities; the other modules are what the advanced features need, kept apart rather than buried in the orchestrator. |
| `notebooks/demo.ipynb`, runs end to end | `notebooks/demo.ipynb`, `Dockerfile` (stage `notebook`), `docker-compose.yml` (profile `notebook`) | Committed with outputs; `uv run poe notebook`, or with Docker only `docker compose --profile notebook run --rm --build notebook`, re-executes it in place (about 10-20 minutes, about 250,000 tokens, a few cents). |
| `tests/test_scenarios.py` | `tests/test_scenarios.py` | Plus unit, flow, contract, integration and live layers ([development.md](development.md#tests)). |
| `docs/architecture.md` | [architecture.md](architecture.md) | Plus decisions, RAG strategies, evaluation, scenarios and development notes. |
| `systems_design/self_service_paradox.md` | not part of this repository | The assignment's second task is out of scope by agreement. The README says so. |
| Optional demo video, linked in the README | not recorded | Optional. |
