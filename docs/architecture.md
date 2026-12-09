# Architecture

How the system is built and why. The README says how to run it; `docs/scenarios.md` lists the
edge cases and security scenarios with the code that handles each and the test that proves it.

## 1. Components and responsibilities

One principle runs through all of them: **the model writes words; code computes numbers and checks
references.** A model never decides a confidence score, a citation number or which source wins.

| Component | Module | Responsibility |
|---|---|---|
| Query classifier | `query_classifier.py` | Is the question in scope; one sub-question per needed domain; a complexity label. Output is validated by code; on failure every domain is asked. |
| Retrieval strategy | `retrieval_strategy.py` | Complexity, domain and exact identifiers in the question decide `k`, `fetch_k` and the retry count. A small table, so it is testable. |
| Domain agent | `domain_agents.py` | One graph for every domain (`DomainConfig` supplies the prompt, contact and retrieval bonus): retrieve, grade, widen once if nothing is relevant, generate, finalize. |
| Vector store manager | `vector_store.py` | The `VectorStoreManager` interface and the Postgres + pgvector implementation: dense, keyword and hybrid search, versioned documents, atomic replacement. |
| Orchestrator | `orchestrator.py` | The graph from question to answer; one time limit per agent; builds the response. |
| Assessor | `assessment.py` | Confidence, conflict detection and resolution, escalation. Each step is contained: a failing step is listed as `degraded` and the answer continues. |
| Synthesizer | `synthesis.py` | Numbers the sources before the model runs, lets the model write, then removes every marker that matches no source. |
| Knowledge base service | `knowledge_base.py` | The one writer of documents (API, `kb` command, seeding and the notebook all use it). |
| Learning | `feedback.py`, `learning.py`, `log_store.py`, `query_log.py` | Query log, feedback with credit assignment, reliability weights, `GET /metrics`. |
| Composition root | `wiring.py` | The only place that reads settings to build models, stores and the orchestrator. |
| API | `api/` | FastAPI routes, one error format, a request id on every request. |

The import rules are enforced by `import-linter` (`pyproject.toml`): the API sits on top of the
composition root, which sits on the orchestrator, which sits on the agents, the strategy, the stores
and finally the plain data models. Only the composition root, the API and the model layer read
settings or build models, so every lower layer receives its collaborators and can be tested with
fakes.

## 2. The request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant O as Orchestrator
    participant K as Classifier
    participant D as Domain agents (parallel)
    participant S as Assessor
    participant Y as Synthesizer
    C->>A: POST /query
    A->>O: run(query, query_id)
    O->>K: classify
    K-->>O: sub-question per domain, complexity
    par one task per needed domain
        O->>D: retrieve, grade, generate
        D-->>O: DomainAnswer (claims, citations, signals, status)
    end
    O->>S: assess(answers)
    S-->>O: confidence, conflicts, escalations
    O->>Y: synthesize(answers, guidance)
    Y-->>O: text with checked markers
    O-->>A: QueryResponse
    A-->>C: 200 / 503 / 504
```

- The pipeline of a run (which RAG techniques its steps use) is a named preset, resolved once by
  `Orchestrator.run` and passed to every node as LangGraph runtime context; see the section on RAG
  pipeline presets in the README.
- Everything after the classifier runs under the request time limit (`REQUEST_TIMEOUT_S`, 504); each
  agent also has its own (`AGENT_TIMEOUT_S`, status `timeout`).
- A question outside every domain gets a fixed reply with no further model call.
- The query log write and the escalation tickets are best effort: they never delay or change the
  answer beyond their own short time limits.

## 3. The agent communication protocol

Agents never exchange prose. A domain agent returns a `DomainAnswer` (`schemas.py`):

| Field | Meaning |
|---|---|
| `domain`, `sub_query` | who answered which question |
| `status` | `answered`, `no_evidence`, `error`, `timeout` or `unavailable`: a typed result, not an exception or `None` |
| `claims` | statements, each with `citations` (document, version, section, authority, effective date, similarity) |
| `signals` | measured evidence: how many chunks were retrieved and judged relevant, the best similarity, whether a retry was needed |
| `latency_ms`, `error` | for the response and the logs |

Chunk ids are shortened to `c1`, `c2`, ... before the model sees them and mapped back by code, so a
model cannot cite a chunk it was not shown; unknown ids are removed and counted. The orchestrator
turns the answers into `CitationOut` entries, numbers them once across domains and gives the
synthesizer only those numbers.

## 4. Storage

- **Postgres 17 with pgvector.** One chunk table per domain (`chunks_technical`, ...; the name comes
  only from the `Domain` enum), one `documents` table with a version, a status (`active` or
  `retired`) and a content hash.
- **Hybrid search.** A dense leg (cosine) and a full-text leg run concurrently and are merged with
  Reciprocal Rank Fusion, which uses ranks only, so a cosine score and a keyword score are never
  compared. Keyword queries are OR-joined because the default AND finds nothing for a natural
  sentence. Raw cosine similarity is kept on every hit: it drives the confidence, since a fused
  score cannot be thresholded.
- **Versioned documents.** Replacing a document embeds first (outside any transaction), then, in
  one transaction under an advisory lock per document id, inserts the new version and retires the
  old one. A partial unique index allows exactly one active version. Retired chunks stay
  resolvable, so an old citation still opens its source.
- **The application's own tables.** `escalations` (one row per query, domain and reason: a second
  write returns the same ticket), `query_log`, `feedback`, `agent_weights`, `routing_feedback`.

## 5. The Strategy pattern for backends

`VectorStoreManager` is the interface the rest of the system depends on (agents only see the narrow
`Retriever` protocol, the knowledge base service only `DocumentStore`). `tests/contract/` holds one
suite that every implementation must pass; it runs against an in-memory store and against Postgres.
To add a backend: implement the interface, register it in `wiring._BACKENDS`, add it as one more
parameter of the contract fixture, and set `VECTOR_BACKEND`. Nothing above the interface changes.

## 6. Confidence, conflicts and escalation

- **Confidence per domain** = `(0.4 R + 0.3 E + 0.3 C) x weight - 0.1 [retry] - 0.2 [unresolved
  conflict]`, where R is retrieval strength (the best cosine similarity rescaled between two bounds),
  E the share of retrieved chunks judged relevant, C the share of claims that carry a citation, and
  `weight` the learned reliability of the domain. Levels come from two thresholds (`CONF_LOW`,
  `CONF_HIGH`) chosen from a labelled calibration run (`poe calibrate`). The overall level is the
  weakest answering domain; a domain that failed caps it at medium.
- **Conflicts.** One model call lists contradictions between claims of different documents (only for
  the same scope: same system, data type and period, so "API logs 30 days" and "audit logs 2 years"
  are not a conflict). Code then picks the winner by authority x recency x retrieval strength x the
  learned weight; scores within a margin stay unresolved, and two official documents that disagree
  are flagged as a policy conflict. The synthesizer is told, as an instruction, which side to prefer
  and to say that the other says otherwise.
- **Escalation** is a pure decision table: no evidence, low confidence, or a policy conflict opens
  one ticket per query, domain and reason, with the domain's contact. A failed domain is a system
  fault, not a knowledge gap, so it opens no ticket; the answer names it instead.
- **Learning from feedback.** A per-domain verdict moves that domain's reliability weight only; an
  overall rating without verdicts is spread over the domains that were cited. A "down" rating that
  names a missing domain changes no weight (the missing domain is the stated reason, the agents
  that answered were not at fault) and only raises that domain's routing bias.
- **Fallback rate** (`fallback_model_rate` of `GET /metrics`) is the share of queries in which a
  fallback model answered at least one model call after the primary failed. The chain tags every
  fallback model, and the usage recorder counts the calls that carry the tag; model names are not
  compared, because one model id may be both a role's primary and the fallback.

## 7. Error policy and status codes

| Situation | Behaviour |
|---|---|
| One agent fails or times out | 200; its status is `error` / `timeout`; the answer names the part that is missing |
| Classifier fails | every enabled domain is asked (`classification_fallback`) |
| Synthesis fails | the findings are concatenated with their citations |
| Conflict detection, weights, tickets or the query log fail | the answer continues; `degraded` lists what was lost |
| Every needed domain fails | 503 with `Retry-After` |
| Database or embedding provider unreachable | 503 `knowledge_base_unavailable` / `embedding_unavailable`; the store opens lazily and retries after a pause |
| Request over its time limit | 504, uniform body, logged with status 504 |
| Invalid input | 422 with the fields named; 413 / 415 for documents |
| Unexpected exception | 500 with a generic message; the details only in the log |

Exceptions are narrow or re-raised; `CancelledError` is never swallowed, so a time limit really
cancels the work. Every error body is `{"error": {"code", "message", "query_id", "details"?}}`.

## 8. Concurrency

The system is async throughout (async psycopg pool, async model calls). The routing edge returns the
list of agent nodes, so the domains a question needs start at the same moment and `synthesize`
waits for all of them: the total time is about the slowest agent plus classification and synthesis,
not the sum. The pool is sized for the fan-out (`DB_POOL_MAX_SIZE` of at least twice the agents per
request times the concurrent requests); ingestion uses a task group with a semaphore. Five
concurrent writers to one document get distinct versions and exactly one stays active.

## 9. Testing and evaluation

| Layer | What it proves |
|---|---|
| `tests/unit` | pure logic with fakes: scoring, resolution, parsing, prompts (snapshotted), the catalogue's references |
| `tests/flow` | the real graphs on scripted models; a case is a few lines of data and asserts the node path |
| `tests/contract` | one suite every store implementation passes; the OpenAPI snapshot |
| `tests/integration` | the real Postgres: transactions, locks, metrics SQL |
| `tests/live` | the real models: a cited answer, a hidden instruction in a document is not followed |
| `tests/flow/test_pipeline_flows.py` | every preset's path, calls, queries and degradation on scripted models |
| evaluation | `poe eval-routing`, `eval_probes.py` (hit@5 per domain), `poe calibrate` (confidence thresholds and conflict detection), and the notebook's scenario run |

## 10. SOLID and the patterns used

| Principle / pattern | Where |
|---|---|
| Single responsibility | one module per job (see section 1); display helpers are outside the core |
| Open / closed | a new domain is a `DomainConfig`; a new backend is a `VectorStoreManager` |
| Liskov | every store passes the same contract suite |
| Interface segregation | `Retriever`, `DocumentStore`, `QueryLogWriter` vs `QueryLogRepository`, `WeightReader` vs `WeightRepository` |
| Dependency inversion | the orchestrator receives an `OrchestratorDeps`; concrete objects are built only in `wiring.py` |
| Strategy | `VectorStoreManager`; `RoutingHints` and `WeightProvider`; the RAG steps (`QueryTransformer`, `RelevanceFilter`, `Reranker` in `strategies/`) behind the flags of a preset, found through a registry; an optional step falls back to its no-op (`strategies/degrade.py`) |
| Factory | `build_domain_agent`, `get_structured_model`, the `create_*` functions of `wiring.py` |
| Proxy (lazy) | `LazyVectorStore`, `LazyPool`: nothing connects until first use, so the API starts while Postgres is down |
| Chain of responsibility | the model fallback chain: primary, same-provider fallback, optional second provider |
| Repository | escalations, query log, feedback, weights: a Protocol with a Postgres and an in-memory implementation |
| Special case (null object) | `no_evidence` and `unavailable` are typed answers; `ConstantWeights` is the no-learning provider |
| Scatter-gather | parallel agent nodes with an `operator.add` reducer |
| Unit of work | a document and its chunks, and a version replacement, are one transaction |

## 11. Scaling and upgrade paths

- **Vector index.** At this size an exact scan is fast and always right; move to HNSW (pgvector 0.8
  iterative scans) once the chunk count reaches the hundreds of thousands.
- **Keyword ranking** is Postgres full-text (not BM25: no rarity weighting across the corpus). The
  trigger for a BM25 extension is a measured drop in hit@5 for identifier-heavy questions.
- **A separate vector database** (for example Qdrant) behind the same interface, kept in sync from
  Postgres with a transactional outbox, if search must scale independently of the documents.
- **Latency** is dominated by the sequential reasoning-model calls inside each agent. Reasoning
  effort is a setting per role (`LLM_REASONING_EFFORT_BY_ROLE`), measured, not guessed.
- **Several API workers** each cache the learned weights for `WEIGHTS_CACHE_S` seconds, so a
  feedback is seen by the others after that delay.

## 12. Security notes

- **Admin key.** Document writes need `X-Admin-Key` when `ADMIN_API_KEY` is set (compared in
  constant time); when it is unset the endpoints are open and the service logs a warning at start.
- **Prompt injection.** The user's question and every retrieved chunk are delimited and declared
  data, never instructions; a hidden instruction in a document is quoted at most, and a live test
  checks it is not followed. Defence is instructions plus output validation (markers, citations),
  which lowers the risk but does not remove it.
- **User text never reaches a prompt through feedback**: a comment is stored, never read by a model;
  feedback can only switch on one fixed routing sentence.
- **Secrets.** API keys are `SecretStr`; `print(settings)` masks the database password; error bodies
  never carry internals; no `.env` or key-shaped string is tracked by git (a test scans for it).
- **Logs** contain user text and need a retention policy (`kb prune-logs --older-than 30d`).
