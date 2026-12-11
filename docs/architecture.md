# Architecture

How the system is built. The reasons for each significant choice, with the options considered and
when to revisit them, are in [decisions.md](decisions.md); this page links to them instead of
repeating them. The README says how to run the system, [rag-strategies.md](rag-strategies.md)
describes the switchable RAG techniques, [evaluation.md](evaluation.md) how the system is
measured, and [scenarios.md](scenarios.md) lists the edge cases and security scenarios with the
code that handles each and the test that proves it.

## 1. Components and responsibilities

One principle runs through all of them: **the model writes words; code computes numbers and checks
references.** A model never decides a confidence score, a citation number or which source wins.

| Component | Module | Responsibility |
|---|---|---|
| Query classifier | `query_classifier.py` | Is the question in scope; one sub-question per needed domain; a complexity label. Output is validated by code; on failure every domain is asked. |
| Routing guard | `routing_guard.py` | After the classifier, no model: one dense search per domain the classifier did not choose; a domain whose best chunk is close enough joins as a *secondary* domain (see section 2a). The two numbers live in the frozen `RoutingPolicy`. |
| Retrieval strategy | `retrieval_strategy.py` | Complexity, domain and exact identifiers in the question decide `k`, `fetch_k` and the retry count. A small table, so it is testable. |
| Domain agent | `domain_agents.py` | One graph for every domain (`DomainConfig` supplies the prompt, contact and retrieval bonus): retrieve, grade, widen once if nothing is relevant (grading only the chunks it has not judged), generate, finalize. |
| Vector store manager | `vector_store.py` | The `VectorStoreManager` interface and the Postgres + pgvector implementation: dense, keyword and hybrid search, versioned documents, atomic replacement. |
| Orchestrator | `orchestrator.py` | The graph from question to answer; one time limit per agent; builds the response. |
| Pipeline strategies | `pipeline.py`, `strategies/` | The flags and named presets of the RAG techniques (grading, merged generation, rewrite, HyDE, rerank, the retry mode) and the strategy classes behind them; see [rag-strategies.md](rag-strategies.md). |
| Assessor | `assessment.py` | Confidence, conflict detection and resolution, escalation. Each step is contained: a failing step is listed as `degraded` and the answer continues. |
| Synthesizer | `synthesis.py` | Numbers the sources before the model runs, lets the model write, then removes every marker that matches no source. |
| Knowledge base service | `knowledge_base.py` | The one writer of documents (API, `kb` command, seeding and the notebook all use it). |
| Learning | `feedback.py`, `learning.py`, `log_store.py`, `query_log.py` | Query log, feedback flags with credit assignment under one `LearningPolicy`, learned reliability of domains and of document versions (trust, not routing), flagged documents, document weights and comments, `GET /metrics`. |
| Offline review | `review.py`, `review_store.py` (`scripts/review.py`, `uv run poe review`) | Reads thumbs-down feedback with the logged trace, a model names the failed stage, code validates the finding, proposes weight steps only where enough reports agree, replays questions with the proposed weights in memory (what-if) and applies them with an audit row; see section 6a. |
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
    participant G as Routing guard
    participant D as Domain agents (parallel)
    participant S as Assessor
    participant Y as Synthesizer
    C->>A: POST /query
    A->>O: run(query, query_id)
    O->>K: classify
    K-->>O: sub-question per domain, complexity
    O->>G: domains the classifier did not choose
    G-->>O: secondary domains (best chunk close enough)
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
  `Orchestrator.run` and passed to every node as LangGraph runtime context; see
  [rag-strategies.md](rag-strategies.md).
- Everything after the classifier runs under the request time limit (`REQUEST_TIMEOUT_S`, 504); each
  agent also has its own (`AGENT_TIMEOUT_S`, status `timeout`).
- A question outside every domain gets a fixed reply with no further model call.
- The routing guard is a graph node between `classify` and the agents (the graph has one shape for
  every preset); the pipeline flag `routing_guard` decides whether it acts in a run.
- The query log write and the escalation tickets are best effort: they never delay or change the
  answer beyond their own short time limits.

### 2a. The routing guard

The classifier is a language model, and the costly mistake is leaving a domain out: part of the
answer is then silently absent. The typical case is a rule that lives in another domain ("how many
reviewers does a hotfix need?" sounds technical, the rule is in compliance). The guard is a
deterministic second look, with no model, that errs towards asking more.

1. For every domain the classifier did **not** choose (and that has an agent), one dense search
   returns that domain's best chunk. The question is embedded once for all of them
   (`DomainProbe.probe`; a backend that cannot do that falls back to one search per domain).
2. A domain whose best chunk has a cosine similarity of at least `guard_similarity` (0.50) joins the
   routing as a **secondary** domain: its sub-question is the original question and its search
   parameters are the ones the retrieval strategy gives that complexity.

What it leaves alone: a failed classification (every domain is asked already) and an out-of-scope
question. It only adds; nothing the classifier chose is removed. A probe that fails or is slow is
contained: the question is routed as the classifier decided. Which pipelines use it is the flag
`routing_guard` of `PipelineFlags`: on for every preset except `naive_2step` and `hybrid_2step`,
which stay a plain retrieve-then-generate baseline. `SharedRouting` shares the classifier's answer
only; the guard runs after it in each run, so each preset's flag decides.

**A secondary domain is trusted less.** Its confidence score and its side of a conflict are
multiplied by `secondary_weight` (0.8), on top of the learned weights; the confidence reasons say
`secondary domain (added by the routing guard): score x 0.80`. A consequence worth knowing: a
secondary domain with perfect evidence scores 0.8, below `CONF_HIGH` (0.85), so an answer that
needed the guard is at most medium and carries the "please verify" note. A secondary domain that
did not answer (no relevant chunk, error, timeout) was a wrong guess of the guard, not a gap in the
knowledge base: the assessor drops it, so it neither lowers the overall confidence nor opens a
ticket; it still shows in the response's domain list.

**Where it shows.** `domains[].secondary` in the response, `classification.secondary_domains`
(domain, similarity, the document that triggered it) in the debug output, `secondary` in each
domain of the query log, and `added_by_guard` per domain in `GET /metrics`, which is the measure
of what the guard costs in agent runs. The notebook (section 6) shows the decision as a table.

**The bar is measured, not guessed.** `uv run poe calibrate-guard` computes every domain's
best-chunk similarity for the 34 labelled routing questions and the 8 demo questions (embedding
calls only, no model) and stores the distributions and a sweep in
`eval/calibration/routing-guard-<date>.json`. The reasoning behind 0.50, and how badly the
distributions overlap, are in [decisions.md](decisions.md#the-routing-guard-instead-of-learned-routing).

### The retry of a domain agent

When the grader keeps nothing, the agent retries once (`widen`, then `retrieve` again, then
`grade`). Every agent does this on its own: a domain that found its evidence never waits for, or
is changed by, another domain's retry.

- **Only new chunks are graded.** A retry searches with twice the `k`, so its list contains the
  chunks of the first round. Their verdicts stand: the grader is asked only about chunks it has
  not judged. The relevant set after the retry is the earlier relevant chunks still in the list
  (none, by construction, when a retry happens) plus the newly judged relevant ones. The merged
  generation has no per-chunk verdicts, so it reads the whole list again.
- **The retry can change the query.** `retry_mode` is `widen` (the default), `rewrite` or `hyde`;
  a retry never repeats a technique that already shaped the first round, and a retry transform
  that fails leaves a plain widen, listed as `retry_transform` in `degraded`.
- **Visible in the trace.** `queries` and `transform` describe the retry's search, `retry` says
  how it searched, and `skipped_judged` how many chunks were not graded again.

The reasons are in [decisions.md](decisions.md#the-smarter-retry).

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
  score cannot be thresholded. Why Postgres, why no vector index, why full-text and not BM25, the
  chunking and the embedding model are in [decisions.md](decisions.md#storage-and-retrieval).
- **Versioned documents.** Replacing a document embeds first (outside any transaction), then, in
  one transaction under an advisory lock per document id, inserts the new version and retires the
  old one. A partial unique index allows exactly one active version. Retired chunks stay
  resolvable, so an old citation still opens its source.
- **The application's own tables.** `escalations` (one row per query, domain and reason: a second
  write returns the same ticket), `query_log`, `feedback`, `agent_weights` (learned reliability of a domain), `document_weights` (of one document version, with a foreign key to `documents` and `ON DELETE CASCADE`) and `weight_changes` (the audit rows of the offline review). A database made by an earlier version may still hold the unused tables `routing_feedback` and `routing_memory` and the columns `query_log.added_by_feedback` and `feedback.missing_domains`; nothing reads or writes them and nothing drops them (no destructive migration).

## 5. The Strategy pattern for backends

`VectorStoreManager` is the interface the rest of the system depends on (agents only see the narrow
`Retriever` protocol, the routing guard only `DomainProbe`, the knowledge base service only
`DocumentStore`). `tests/contract/` holds one
suite that every implementation must pass; it runs against an in-memory store and against Postgres.
To add a backend: implement the interface, register it in `wiring._BACKENDS`, add it as one more
parameter of the contract fixture, and set `VECTOR_BACKEND`. Nothing above the interface changes.

## 6. Confidence, conflicts and escalation

- **Confidence per domain** = `(0.4 R + 0.3 E + 0.3 C) x weight x document x discount - 0.1 [retry]
  - 0.2 [unresolved conflict]`, where R is retrieval strength (the best cosine similarity rescaled
  between two bounds), E the number of chunks the grader judged relevant (two are enough), C the
  share of claims that carry a verified citation, `weight` the learned reliability of the domain,
  `document` the lowest learned reliability among the document versions the domain cited (a reason
  names it) and `discount` 1.0, except 0.8 (`secondary_weight`) for a domain the routing guard
  added; `weight` and `document` are 1.0 when nothing was judged. Levels come from
  two thresholds (`CONF_LOW`, `CONF_HIGH`) chosen from a labelled calibration run (`poe calibrate`).
  The overall level is the weakest answering domain; a domain that failed caps it at medium.
- **The model's own judgement only lowers the level.** The generator ends its structured answer
  with `support`: `full`, `partial` or `none`. Code applies it as a cap *after* the score has
  chosen the level: `partial` caps the level at medium, `none` at low. The numeric score is
  unchanged, and the response says whether the cap applied (`capped`) and why. A domain capped to
  low is escalated like any low-confidence domain. Why a cap and not a term of the score:
  [decisions.md](decisions.md#the-agents-self-assessment-only-lowers-confidence).
- **Conflicts.** One model call lists contradictions between claims of different documents (only for
  the same scope: same system, data type and period, so "API logs 30 days" and "audit logs 2 years"
  are not a conflict). Code then picks the winner by authority x domain precedence x recency x retrieval
  strength x the domain's learned reliability x the cited document's learned reliability (times
  `secondary_weight` for a side from a secondary domain); each side is scored by its best
  citation, and the reason names the factor with the biggest lead. Scores within a margin
  (15%) stay unresolved, and two official documents that disagree
  are always flagged as a policy conflict and escalated, even when the score prefers one side. The synthesizer is told, as an instruction, which side to prefer
  and to say that the other says otherwise.
- **Escalation** is a pure decision table: no evidence, low confidence, or a policy conflict opens
  one ticket per query, domain and reason, with the domain's contact. A failed domain is a system
  fault, not a knowledge gap, so it opens no ticket; the answer names it instead. Tickets go to an
  `EscalationRepository`; a deployment without a ticket system uses `NullEscalationRepository`
  ([decisions.md](decisions.md#escalation-is-pluggable)).
- **Learning from feedback**: see section 6a.
- **Fallback rate** (`fallback_model_rate` of `GET /metrics`) is the share of queries in which a
  fallback model answered at least one model call after the primary failed. The chain tags every
  fallback model, and the usage recorder counts the calls that carry the tag; model names are not
  compared, because one model id may be both a role's primary and the fallback.

## 6a. Learning from feedback

The whole loop in one picture: a click moves at most one document's weight; everything else is
recorded and diagnosed later by the offline review, which can move a document's or a domain's
weight only when two reports agree and after a what-if replay.

```mermaid
flowchart LR
    U["user: thumbs up/down,<br/>flags on sources, comment<br/>(web page or POST /feedback)"] --> FB["feedback.py<br/>(store + credit)"]
    FB -->|"incorrect on source [n]"| DW["document weight<br/>(doc_id, version),<br/>20% of the way to 0.0"]
    FB -->|"any other flag, rating, comment"| REC["recorded only"]
    REC --> RV["offline review<br/>(poe review)"]
    DW --> RV
    RV -->|"wrong_document, 2 reports"| DW2["document weight"]
    RV -->|"generation, 2 reports"| AW["domain weight"]
    RV -->|"routing / retrieval / knowledge_gap"| REP["report for a person"]
    DW2 & AW & DW --> ANS["next answers:<br/>confidence and conflict score"]
```

**Users report what they can see.** A user votes `up` or `down`; they do not know the agents or
the domains, but they see the numbered sources under an answer. So a thumbs-down can carry `flags`
and a comment, and the system, not the user, works out which document is meant:

```json
{"query_id": "...", "rating": "down",
 "flags": [{"flag": "incorrect", "marker": 2}, {"flag": "missing_information"}],
 "comment": "The travel limit changed this year."}
```

The query log keeps the numbered sources of every answer (marker, chunk, document, version,
domain), so a marker finds its document and domain. An unknown marker is a 422 that lists the
sources the answer has; flags on an `up` rating, a source flag without a marker or an answer flag
with one are 422 too.

| Report | Scope | What happens at once | Read later by |
|---|---|---|---|
| `incorrect` | one source | the weight of **that document version** moves towards 0.0 at the explicit rate (0.2); the domain's weight is not changed; the document's flag count rises | the review, the flagged-documents list |
| `not_relevant` | one source | stored; the document's flag count rises; no weight moves (a document that does not fit one question may fit the next) | the review (a retrieval hint), the list |
| `did_not_answer` | the answer | stored; no weight moves | the review |
| `missing_information` | the answer | stored with the comment and counted in the metrics; no weight moves (routing is the guard's job, see section 2a) | the review, a person |
| none, `up` or `down` | the answer | counted in the metrics; no weight moves | the review (a `down`) |
| `comment` | the answer | stored (up to 1000 characters), never read while answering | the review, a person |

Two flags on one document, even in different sections of an answer, are one judgement of it (the
harshest). The `comment` is listed in `GET /metrics` for a person and is read by a model only in
the offline review below. `GET /metrics` also lists the documents flagged most often (how many
answers flagged each as `incorrect` and as `not_relevant`) and the documents the system now
trusts less (`document_weights`, weight below 1.0), so an owner can review them; the system never
edits a document itself. `GET /metrics` needs the admin key when one is set, because it shows
user text.

The field `domains` (a verdict per domain) names domains directly. It is the expert path for
administrators and tests, and with the default policy the only request that moves a domain's
weight; the page and the notebook use the flags.

**Three numbers, three meanings.**

| Number | Meaning | Who sets it | Where it acts |
|---|---|---|---|
| domain precedence | how much a domain counts when domains disagree | a person: `DomainConfig.precedence`, compliance 1.0, technical 0.8, business 0.8 | the conflict score only |
| domain reliability (`agent_weights`, 0.2 to 1.0) | how far a domain's answers can be relied on | an expert verdict, the offline review (`generation`) | confidence and conflict score |
| document reliability (`document_weights`, 0.2 to 1.0, key `(doc_id, version)`, 1.0 when absent) | how far one version of a document can be relied on | a user's `incorrect` flag, the offline review (`wrong_document`) | confidence and conflict score |

Importance is not reliability, and a domain weight cannot settle a conflict inside one domain
(two official compliance documents, `CMP-RET-001` and `CMP-RET-002`, give 3 and 5 years; both
sides of that conflict have the same domain weight). A new version of a document starts at 1.0,
so uploading a corrected document clears the distrust; a hard delete of a document removes its
weights (foreign key with `ON DELETE CASCADE`). The reasons are in
[decisions.md](decisions.md#three-numbers-domain-precedence-domain-reliability-document-reliability).

**Where the learned numbers act.**

| Number | Read by | Effect |
|---|---|---|
| domain reliability | `confidence.py` | the domain's score is multiplied by it; the score gives the level: medium adds a "please verify" note, **low** leaves the domain out of the answer, opens a ticket and shows in the metrics |
| document reliability | `confidence.py` | the score is also multiplied by the **lowest** weight among the documents the domain cited; a reason names that document (`document SEC-POL-001 v1 weight 0.51`) |
| domain and document reliability | `conflict_resolution.py` | each side of a conflict is scored `authority x precedence x recency x retrieval x domain reliability x document reliability` (the side's best citation); the reason names the factor with the biggest lead, such as `document CMP-RET-002 v1 is distrusted (0.41)` |
| domain precedence (config, not learned) | `conflict_resolution.py` | the conflict score only, never the confidence; `compliance outranks technical (domain precedence 1.00 vs 0.80)` |
| `secondary_weight` (0.8, `RoutingPolicy`, not learned) | `confidence.py`, `conflict_resolution.py` | the confidence and the conflict score of a domain the routing guard added |

Escalation is pluggable: the tickets go to an `EscalationRepository`; `NullEscalationRepository`
serves deployments without a ticket system, where a low domain is still left out of the answer.
Two official documents that disagree stay a `policy_conflict` and are escalated even when a
distrusted document makes the preference flip: a person has to fix the policy.

**The offline review.** A user cannot say where the pipeline failed; the query log can.
`review.py` (with `review_store.py`, run by `uv run poe review`, `scripts/review.py`) reads
thumbs-down feedback that nobody has reviewed yet, each with its question, comment, flags and
the logged trace, and one model call per item (the `review` model role) names the stage that
most likely failed:

```mermaid
flowchart LR
    F["feedback + logged trace"] --> J["ReviewJudge<br/>(one model call per item)"]
    J --> V["validate_finding<br/>(code)"]
    V --> P["propose<br/>(code, needs 2 reports)"]
    P --> W["what-if replay<br/>(weights in memory)"]
    P --> A["apply<br/>(weights + audit rows)"]
```

| Stage | Meaning | Result |
|---|---|---|
| `wrong_document` | a cited document is itself wrong or outdated | that document version towards 0.0 (proposal) |
| `generation` | the domain had the right sources and wrote something else | that domain towards 0.0 (proposal) |
| `routing` | a domain that was needed was not asked, or one that was not needed was | recommended action: check the classifier prompt and the guard's bar |
| `retrieval` | the right domain was asked and could answer, but its search missed it | recommended action: check `k`, the search mode and the strategy |
| `knowledge_gap` | no document can answer | recommended action: write the missing document |
| `unclear_question` | the question was too vague | nothing to change |

- **Code checks the judge.** A `wrong_document` must name a document version the answer cited
  (its domain is taken from the citation); `generation` and `retrieval` must name a domain the
  query asked, and `generation` one that answered; `routing` and `knowledge_gap` may name a known
  domain that was not asked. Anything else is dropped and counted. The model labels a stage and
  never sets a number.
- **A gate.** A weight is proposed only when `LEARNING_REVIEW_MIN_REPORTS` (2) different queries
  agree; each agreeing report is one step of `LEARNING_RATE_REVIEW` (0.2). Fewer is listed as
  pending and its feedback stays unreviewed for the next run.
- **What-if.** `--what-if` answers the affected questions twice through the real orchestrator,
  once with the current weights and once with the proposed ones held in memory (a weight provider
  that cannot write, no query log, no tickets), and shows both.
- **Apply.** Without `--apply` nothing is written. With it, one transaction moves the weights by
  the proposals' steps, writes one audit row per weight to `weight_changes` (kind, before,
  after, evidence, query ids, note) and sets `reviewed_at` on the feedback that backs a proposal
  or has a finding that needs no weight change.
- **Prompt injection.** The question and the comment are user text. They reach the model inside
  `<question>` and `<comment>` tags that the prompt (`REVIEW_RULES`) declares data, and every
  output is validated against the logged answer, so a hostile comment cannot name a document or
  a domain the answer did not have, and cannot move a weight without the gate.
- **Batch.** The review is meant to run as a batch job. The OpenAI Batch API (cheaper, no effect
  on answer latency) suits it and is not implemented; the judge is behind a protocol.

The reasons are in [decisions.md](decisions.md#users-report-an-offline-review-diagnoses).

**What is learned is trust, not routing.** Users cannot teach the system which domain a question
needs: that is the guard's job and needs no users.

**One policy object.** Every tunable number of the learning is a field of the frozen `LearningPolicy`
(`learning.py`), built from the settings by `wiring.create_learning_policy` and listed in
`.env.example`: the rates (0.2 explicit, 0.1 overall, 0.2 review), the targets of the verdicts and
of an `incorrect` source, the weight range (0.2 to 1.0) and the number of reports the review
needs (2). What a flag does is a table, `flag_rules` (flag -> effect and target): `incorrect` is
`weight_of_cited_document`, the other three are `record_only`, not a branch. The effects
`weight_of_cited_domain` and `weight_of_contributors` stay available as data and the defaults use
neither. The credit stored with each feedback carries its own numbers and the kind of weight it
moved (domain or document), so correcting a feedback reverses exactly what it applied, even after
the policy changed. See [decisions.md](decisions.md#one-learningpolicy-holds-every-number).

**Limits.** A few mistaken or malicious flags can lower a document's weight until a person
corrects the feedback or a new version of the document is uploaded; the floor (0.2) means a
document or domain is never silenced, and the weight is visible in `GET /metrics`. The review is
only as good as its judge, which sees the logged trace and the flags but not the text of the
documents, and independent reports mean different queries, not different users (there is no user
identity). Several API workers see a change after `WEIGHTS_CACHE_S`. Routing is not learned from
feedback; why is in [decisions.md](decisions.md#the-routing-guard-instead-of-learned-routing).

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

**Logs.** Every module logs through the standard `logging` package, configured once by
`utils.configure_logging`. A middleware gives each request an id, and every log line of that
request carries it (a `ContextVar` follows the `await` calls and the agents' tasks), as do the
`X-Query-ID` header, the response body, the query log and the LangSmith trace. The same middleware
writes one access line per request: method, path (never the query string), status and duration.
`LOG_FORMAT=text` (the default) is for a terminal; `LOG_FORMAT=json` writes one JSON object per
line (`time`, `level`, `logger`, `query_id`, `message`, the access fields, an `exception` with the
traceback) for a log platform such as Loki, Datadog or CloudWatch, which can then show every line
of one request and alert on status and duration. Uvicorn's own lines go through the same handler,
and its access log is replaced by ours. In both formats API keys and database passwords are
masked in the finished line, tracebacks included. An expected outage is one WARNING line; an
unknown failure keeps its traceback at ERROR. User text (questions, comments) is not logged; it
lives in the query log, which has a retention command (`kb prune-logs`).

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
| evaluation | the harness of [evaluation.md](evaluation.md) (generated questions, answer judge, noise floor, regression gate); `poe eval-routing`, `eval_probes.py` (hit@5 per domain), `poe calibrate` (confidence thresholds and conflict detection), and the notebook's scenario run |

## 10. SOLID and the patterns used

| Principle / pattern | Where |
|---|---|
| Single responsibility | one module per job (see section 1); display helpers are outside the core |
| Open / closed | a new domain is a `DomainConfig`; a new backend is a `VectorStoreManager` |
| Liskov | every store passes the same contract suite |
| Interface segregation | `Retriever`, `DomainProbe`, `DocumentStore`, `QueryLogWriter` vs `QueryLogRepository`, `WeightReader` vs `WeightRepository` |
| Dependency inversion | the orchestrator receives an `OrchestratorDeps`; concrete objects are built only in `wiring.py` |
| Strategy | `VectorStoreManager`; `DomainProbe`, `WeightProvider` (the cached database one, a constant one, the in-memory `WhatIfWeights`) and `ReviewJudge` (the model judge and a scripted one); the RAG steps (`QueryTransformer`, `RelevanceFilter`, `Reranker` in `strategies/`) behind the flags of a preset, found through a registry; an optional step falls back to its no-op (`strategies/degrade.py`) |
| Factory | `build_domain_agent`, `get_structured_model`, the `create_*` functions of `wiring.py` |
| Proxy (lazy) | `LazyVectorStore`, `LazyPool`: nothing connects until first use, so the API starts while Postgres is down |
| Chain of responsibility | the model fallback chain: primary, same-provider fallback, optional second provider |
| Repository | escalations, query log, feedback, weights: a Protocol with a Postgres and an in-memory implementation |
| Special case (null object) | `no_evidence` and `unavailable` are typed answers; `ConstantWeights` is the no-learning provider |
| Scatter-gather | parallel agent nodes with an `operator.add` reducer |
| Unit of work | a document and its chunks, and a version replacement, are one transaction |

## 11. Scaling and upgrade paths

Each trigger is written down with its reasoning in [decisions.md](decisions.md).

- **Vector index.** At this size an exact scan is fast and always right; HNSW (pgvector's
  iterative scans) once a table passes about 100,000 chunks or retrieval time goes over budget.
- **Keyword ranking** is Postgres full-text (not BM25: no rarity weighting). The trigger for a
  BM25 extension is a measured drop in hit@5 for identifier-heavy questions.
- **A second vector backend** behind the same interface, kept in sync from Postgres with a
  transactional outbox, if search must scale independently of the documents.
- **Latency** is dominated by the sequential reasoning-model calls inside each agent. Reasoning
  effort is a setting per role (`LLM_REASONING_EFFORT_BY_ROLE`), chosen by measurement.
- **Several API workers** each cache the learned weights for `WEIGHTS_CACHE_S` seconds, so a
  feedback is seen by the others after that delay.

## 12. Security notes

- **Admin key.** Document writes need `X-Admin-Key` when `ADMIN_API_KEY` is set (compared in
  constant time); when it is unset the endpoints are open and the service logs a warning at start.
- **Prompt injection.** The user's question and every retrieved chunk are delimited and declared
  data, never instructions; a hidden instruction in a document is quoted at most, and a live test
  checks it is not followed. Defence is instructions plus output validation (markers, citations),
  which lowers the risk but does not remove it.
- **User text and feedback.** No answering prompt, and not the routing, ever sees a comment. A
  comment (and the question) reaches a model only in the offline review, which runs on demand,
  not on a request: it is wrapped in tags and declared data, and what the model returns is
  validated in code against the logged answer (a document or domain the answer did not have is
  dropped) and gated (several reports must agree) before a weight moves, by fixed steps within
  fixed bounds. Nothing is applied without the explicit `--apply`.
- **Secrets.** API keys are `SecretStr`; `print(settings)` masks the database password; error bodies
  never carry internals; no `.env` or key-shaped string is tracked by git (a test scans for it).
- **Logs** contain user text and need a retention policy (`kb prune-logs --older-than 30d`).
