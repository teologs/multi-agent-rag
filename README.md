# Multi-Agent RAG

A question about a company is split by a classifier into one sub-question per knowledge domain
(technical, business, compliance), answered **in parallel** by three RAG agents that each search
their own knowledge base, and merged into one answer with numbered citations. Every answer carries
a confidence level; sources that contradict each other are detected and settled by code (an
official policy beats a wiki page, compliance outranks the other domains, a newer document beats an older one, two official documents that
disagree are escalated); parts the system cannot confirm are escalated to a person.
Built with FastAPI, LangGraph and Postgres + pgvector.

```mermaid
flowchart LR
    Q[question] --> C[classify]
    C --> G[routing guard]
    G -->|out of scope| X[fixed reply]
    G --> T[technical agent]
    G --> B[business agent]
    G --> P[compliance agent]
    T & B & P --> A[assess: confidence, conflicts, escalation]
    A --> S[synthesize: checked citations]
    S --> R[answer]
```

Each agent is a small graph of its own: retrieve, grade, widen once if nothing is relevant (on its
own, per domain), generate, finalize. The model writes words; **code** numbers the sources, scores the confidence,
picks the winner of a conflict and removes every citation the model invented.

## Quick start (Docker only)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with
the Compose plugin) and an OpenAI API key. Nothing else is installed. Run it from the repository
folder, on Windows in PowerShell:

```powershell
$env:OPENAI_API_KEY = "sk-..."
docker compose --profile app up --build
```

On macOS and Linux:

```bash
export OPENAI_API_KEY=sk-...
docker compose --profile app up --build
```

This starts Postgres with pgvector, loads the 42 documents of `data/` once (a second start changes
nothing and spends no tokens) and then starts the API (it waits until the documents are loaded). When the log says the API started, **open
<http://localhost:8000>**: a page to ask a question (five example questions are one click away),
read the answer with its numbered sources, confidence, conflicts and escalations, open the text of
any source, and rate the answer. "Show internals" adds the classification, what each agent
searched and the tokens used per model. The interactive API documentation (Swagger) is at
<http://localhost:8000/docs>; `/metrics` needs the `X-Admin-Key` header when `ADMIN_API_KEY` is set.

The key is the only required setting. The models default to the smallest, fastest setup (`gpt-5-nano` at
minimal reasoning effort, `gpt-5-mini` as the fallback). To use another model, set `LLM_PRIMARY_MODEL` the same way as the key (for example
`$env:LLM_PRIMARY_MODEL = "gpt-5-mini"`); `.env.example` lists the other settings, and a `.env`
next to `docker-compose.yml` works as well as shell variables.

Stop everything with `docker compose --profile app down` (the loaded documents stay in the
`pgdata` volume).

| Problem | What to do |
|---|---|
| `error during connect` or `docker daemon is not running` | Start Docker Desktop and wait until it says it is running. |
| `port is already allocated` for 8000 | Choose another port: `$env:API_PORT = "8080"` (or `export API_PORT=8080`), then open <http://localhost:8080>. |
| `required variable OPENAI_API_KEY is missing a value` | Set the key as shown above, in the same terminal. |
| "The knowledge bases needed for this question are unavailable", or the answer says "Not available: ... the knowledge base could not be queried" | The model calls failed: the key has no credit or no access to the model (check the billing page of your OpenAI account), or `LLM_PRIMARY_MODEL` names a model the key cannot use. `docker compose logs api` shows the provider's message. |

**For development** (needs [uv](https://docs.astral.sh/uv/); on Windows `winget install --id=astral-sh.uv -e`):
`uv sync`, copy `.env.example` to `.env` and add the key, `uv run poe up`, `uv run poe seed`,
`uv run poe dev`; `uv run poe check-all` runs every offline gate (lint, format, strict types,
import layers, tests, notebook check). `uv sync` installs Python 3.12 if it is missing and puts the
locked packages in `.venv` inside this folder; nothing is installed globally. Without uv,
`requirements.txt` (generated from `uv.lock`) installs the runtime packages with pip on Python 3.12.
`uv run poe review` reads the thumbs-down feedback offline and proposes weight changes (it only
reports unless you add `--apply`). The commands, test layers, Studio and tracing are in
[docs/development.md](docs/development.md).

## The demo

`notebooks/demo.ipynb` is the demonstration. It is committed **with its outputs**, so it reads on
GitHub without running anything (a static copy is in [`docs/demo.html`](docs/demo.html)). How to
run it yourself is [below](#run-the-notebook-yourself). Its sections:

| Section | What it shows |
|---|---|
| 3 to 5 | The architecture; the three assignment questions live; under the hood for the first (sub-questions, search parameters, ranked chunks, the protocol, a citation traced to its chunk) |
| 6 to 8 | Conflicts (a wiki page against a policy; two official policies that disagree, and how a document weight from the offline review changes which one leads); the routing guard adding a domain the classifier missed; a gap escalated to a person; one agent failing on purpose |
| 9 to 11 | Every edge case and security scenario of [docs/scenarios.md](docs/scenarios.md) as a self-checking cell; knowledge updates; learning from feedback (a source flagged incorrect lowers its document's trust, before and after; the offline review; domain precedence); monitoring |
| 11a to 13 | Eight questions under ten of the eleven RAG presets (recorded, with close-ups, and on a stronger model); quality numbers; limitations |

Also: the web page at <http://localhost:8000> (ask, open a source, flag an incorrect source and see the
response), `uv run python scripts/ask.py "..." --debug`, and LangGraph Studio for node-by-node
runs. Every answer of the recorded strategy comparison is in [docs/demo-run.md](docs/demo-run.md).
The optional demo video has not been recorded.

### Run the notebook yourself

A run takes 10 to 20 minutes and about 250,000 tokens (a few cents) on the default models. It calls
the system in-process (no API server needed) against the real Postgres and the real models. It
first resets the demo state: its own earlier questions and documents, every learned weight and all
feedback (it refuses to run when `APP_ENV=prod`).

**With Docker only** (the key set as in the [quick start](#quick-start-docker-only)):

```bash
docker compose --profile notebook run --rm --build notebook
```

This starts Postgres and loads the documents if that has not happened yet, runs the notebook in a
container and writes the executed copy back to `notebooks/demo.ipynb`.

**With uv** (see "For development" above):

1. `uv sync`
2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
3. `uv run poe up` and `uv run poe seed` (skip both when the Docker quick start already runs: it
   uses the same database).
4. `uv run poe notebook` executes it in place. To run it cell by cell instead, open it in VS Code
   with the `.venv` kernel, or start Jupyter with `uv run --with jupyterlab jupyter lab`.

Afterwards `uv run poe check-notebook` checks the saved outputs (no error, no failed scenario, no
key-shaped string) and `uv run poe notebook-html` refreshes `docs/demo.html`.

## How the assignment's requirements are met

One line per requirement; the full map (modules, tests, notebook section, documents) is in
[docs/requirements.md](docs/requirements.md).

**Technical implementation**

| Requirement | How it is done | Code |
|---|---|---|
| Agent communication protocol | Agents never exchange prose. Each returns a typed `DomainAnswer`: a status, claims with structured citations, measured confidence signals, timing. Parallel agents append their answers to the orchestrator's state through a reducer. | `schemas.py`, `orchestrator.py` |
| Query decomposition | One classifier call decides the scope, the domains and one self-contained sub-question per domain; code keeps one per domain. The routing guard adds a domain the classifier missed when its documents are close to the question. | `query_classifier.py`, `routing_guard.py` |
| Dynamic retrieval strategy | The model labels the complexity; a table in code turns the label, the domain and identifiers in the question into `k`, the candidate pool and the retry budget. A retry widens the search. Eleven switchable RAG presets add rewriting, HyDE and reranking. | `retrieval_strategy.py`, `strategies/` |
| Result synthesis | Code numbers the sources of all domains, tells the model which side of a conflict to prefer, and removes every citation marker that matches no source. Low-confidence parts are left out; if the model fails, the findings are joined without it. | `synthesis.py` |
| Basic learning mechanism | A user flags a numbered source as `incorrect`, which lowers that document version's weight; other feedback is recorded. An offline review reads the feedback with the logged trace, names the failed stage, and proposes weight changes when two reports agree, with a what-if replay first. | `feedback.py`, `learning.py`, `review.py` |

**Advanced features**

| Requirement | How it is done | Code |
|---|---|---|
| Conflict resolution with confidence scoring | A model detects contradicting claims; code scores each side by authority, domain precedence, recency, retrieval strength and learned weights, prefers a clear winner and escalates two official documents that disagree. Confidence per domain comes from measured signals, never from the model's opinion. | `conflicts.py`, `conflict_resolution.py`, `confidence.py` |
| Citation tracking | The model cites aliases of the chunks it was shown; code rebuilds each citation from the database (document, version, section, snippet) and drops invented ones. `GET /chunks/{id}` opens the exact source, even of a retired version. | `domain_agents.py`, `synthesis.py`, `api/routes_documents.py` |
| Knowledge updates | Documents are versioned: an update inserts the new version and retires the old one in one transaction; unchanged content is detected by hash and costs nothing. Upload through the API, the CLI or the seed. | `knowledge_base.py`, `vector_store.py`, `kb_cli.py` |
| Performance monitoring | Every query is logged with per-domain status, latency, confidence and tokens; `GET /metrics` reports success, no-evidence, error and timeout rates, latency percentiles, fallback use, escalations and feedback. One access log line per request, as text or JSON (`LOG_FORMAT=json`); `GET /health` checks the dependencies. | `query_log.py`, `log_store.py`, `usage.py`, `health.py` |

**Code quality and documentation**

| Requirement | How it is done |
|---|---|
| Clean, well-structured code | One module per responsibility, narrow `Protocol` interfaces, one composition root (`wiring.py`); import layers enforced by `import-linter`, `mypy --strict`, `ruff`. |
| Docstrings and comments | Every module starts with a docstring stating its job and rules; a missing docstring fails the linter; comments say why. |
| Demonstration with example queries | `notebooks/demo.ipynb`, committed with its outputs (also [`docs/demo.html`](docs/demo.html)); the web page; `scripts/ask.py`. |
| Error handling and edge cases | A failure stays inside the part that failed and becomes a status; one JSON error shape with the request id; 58 scenarios in [docs/scenarios.md](docs/scenarios.md), each with its code and tests, run by the notebook; 2,173 tests. |

## Key decisions

Each decision links to its full entry in [docs/decisions.md](docs/decisions.md) (context, options,
trade-off, when to revisit). The scale behind most of them: 42 documents, about 300 chunks per
domain.

| Decision | Why, and why not the alternative |
|---|---|
| [Postgres with pgvector instead of a vector database](docs/decisions.md#postgres-and-pgvector-instead-of-a-separate-vector-database) | For a production system with millions of vectors I would use a dedicated vector database such as Qdrant, so search can scale on its own. But it is a second store next to the relational one: replacing a document and its chunks would need a transactional outbox and a worker to copy every change across, and a search would see a new version only eventually. For 42 documents that is machinery without a benefit. One Postgres holds documents, versions, chunks, the query log, feedback, weights and tickets, so a new version is one transaction and the next search sees it. The store sits behind the `VectorStoreManager` interface with contract tests, so a Qdrant backend can be added without touching the agents. |
| [An exact vector scan, no HNSW index](docs/decisions.md#an-exact-vector-scan-with-no-hnsw-index) | Scanning about 300 chunks takes milliseconds and finds the true nearest chunks every time. HNSW is approximate: it trades recall for speed, adds parameters to tune (`m`, `ef_search`), and combined with the filter on active documents it can return fewer than `k` rows, which makes "nothing found" ambiguous. It pays off from roughly 100,000 chunks per table; then pgvector's HNSW with iterative scans keeps the filter correct. |
| [Chunking by Markdown headers, then size (900 characters, 150 overlap)](docs/decisions.md#chunking-by-markdown-headers-900-characters-with-150-overlap) | The documents were written for this project as clean Markdown with one topic per heading, so the headings are the natural boundaries: of 287 sections the median is about 250 characters and only 5 exceed 900, so almost every chunk is one whole section and a citation points at a whole rule. The size limit only splits the few long sections. Other strategies fit other documents: fixed-size or recursive splitting for text without structure (transcripts, emails), semantic chunking for long prose that changes topic without headings, layout-aware parsing for PDFs with tables, contracts and code, parent-child chunks when a rule needs its surrounding section. On this corpus they have little to improve; the [full comparison](docs/decisions.md#chunking-by-markdown-headers-900-characters-with-150-overlap) says when each fits. |
| [Hybrid search fused by RRF; Postgres full-text, not BM25](docs/decisions.md#postgres-full-text-ranking-instead-of-bm25) | The keyword leg is there for identifiers such as `ERR-5021` that embeddings handle poorly. What BM25 adds over Postgres full-text ranking is inverse document frequency: a rare term counts more than a common one. In 42 documents that matters little: the document id and title are in the indexed text, so an identifier matches anyway; the dense leg carries the meaning; and the hand-written retrieval probes already hit at 5 in 27 of 27 cases. BM25 would need an extension (ParadeDB `pg_search`) or a separate engine; the trigger to add it is hit@5 dropping on identifier-heavy questions. The two legs are fused by rank (RRF), not by a weighted sum of scores, because a cosine similarity and a full-text rank are on different scales and a weighted sum would need calibrating. |
| [LangGraph: explicit graphs, parallel nodes, no checkpointer](docs/decisions.md#explicit-langgraph-graphs-instead-of-free-running-agents) | The assignment describes a known flow: classify, ask the specialists in parallel, check and merge. LangGraph expresses exactly that: a typed state, nodes for the steps, conditional edges for the routing and for the one widened retry, parallel branches whose answers a reducer collects, and every run visible node by node in Studio and in traces. The flow is fixed by code and the models do the language work inside it, so the number of model calls is bounded and every path is asserted by a test. A free tool-calling supervisor agent would choose its own steps: more calls, unpredictable cost and latency, and paths that cannot be enumerated in tests. Plain `asyncio` could run the agents in parallel, but would lose the graph view, Studio and the per-node trace. Named nodes, one per domain, replace `Send` because there is exactly one sub-question per domain; there is no checkpointer because every question is independent and nothing waits for a person. |
| [The model writes words, code computes numbers](docs/decisions.md#the-model-writes-words-code-computes-numbers) | A model's own confidence is poorly calibrated and a model can invent a citation. So confidence is computed from measured signals (retrieval similarity, how many relevant chunks were found, how many claims cite a verified source, the learned weights), code numbers the sources and removes any citation marker that does not point at a retrieved chunk. The model detects that two statements contradict each other, which is language work; who wins is a policy (official beats wiki, newer beats older) that must be the same every time and explainable, so code decides it. |
| [The agent's self-assessment only lowers confidence](docs/decisions.md#the-agents-self-assessment-only-lowers-confidence) | Averaging the model's stated confidence into the score would let a confident but wrong answer raise weak evidence. As a cap it can only lower the score. |
| [Escalation behind an interface](docs/decisions.md#escalation-is-pluggable) | When to escalate (no evidence, low confidence, two official documents that disagree) is a tested decision table; where the ticket goes is a deployment detail. Here tickets are rows in Postgres; a real deployment plugs a ticket system in behind the same `EscalationRepository`, and a plain question-answering service uses the null one and still leaves low-confidence parts out. Writing to a table directly would tie the decision to one storage. |
| [Failures stay inside the failing part](docs/decisions.md#failures-stay-inside-the-part-that-failed) | One domain timing out should not throw away two good answers. A failed agent becomes a status in the response and the answer says what is missing; only when every agent fails is the request a 503. |
| [Versioned documents, atomic switch](docs/decisions.md#versioned-documents-with-an-atomic-switch) | Overwriting a document in place would break the citations of earlier answers and let a search see half a document during the update. A changed upload becomes a new version and the old one is retired in the same transaction; "one active version per document" is a database constraint, and old citations keep resolving. |
| [Users flag sources, not agents](docs/decisions.md#users-flag-sources-not-agents) | A user sees numbered sources, not agents or domains, so feedback is built from what a user can judge: `incorrect` on a source moves only that document's weight. Moving a domain's weight on one click would punish every document of the domain for one bad page. Every number of learning lives in one `LearningPolicy`. |
| [Three numbers: domain precedence, domain reliability, document reliability](docs/decisions.md#three-numbers-domain-precedence-domain-reliability-document-reliability) | One learned number per domain mixed two meanings: how important a domain is (compliance should outrank a wiki whatever users click) and how reliable it has proven. Precedence is now fixed configuration, used only when sources conflict; reliability is learned. A domain weight also cannot settle a conflict between two documents of the same domain; a document weight can, and a corrected new version starts trusted again. |
| [Users report, an offline review diagnoses](docs/decisions.md#users-report-an-offline-review-diagnoses) | A thumbs-down says the answer was bad, not where the pipeline failed (routing, retrieval, a missing document, the model, one wrong document). Moving a weight on every click would punish the wrong part; a person reading all feedback does not scale. A model reads each thumbs-down with its comment and logged trace and names the stage; code checks the finding against the trace, moves a weight only when two reports agree, replays the question with the new weight first, and audits every change. |
| [A routing guard after the classifier, not learned routing](docs/decisions.md#the-routing-guard-instead-of-learned-routing) | A rule that lives in another domain is what the classifier misses. Learning routing from users needs many reports of the same question and fixes it only after wrong answers; asking every domain every time multiplies the calls and the false conflicts. The guard runs one similarity search per skipped domain and adds a domain whose best chunk is close enough, as a secondary domain trusted less (0.8). It is deterministic and needs no users; its bar is measured ([how the distributions overlap](docs/decisions.md#the-guards-similarity-bar-and-how-badly-the-distributions-overlap)). |
| [A model and a reasoning effort per role](docs/decisions.md#a-model-and-a-reasoning-effort-per-role) | The roles need different strength. Measured on 32 hard questions: a stronger model on routing and conflict detection gave the largest gain (out-of-scope questions refused 60% to 100%, key facts 0.54 to 0.67); a stronger model everywhere did not improve the answers further. The minimal reasoning effort on the classifier and the grader caused most failures on gaps and scope. |
| [Switchable RAG presets, `graded` by default](docs/decisions.md#pipeline-strategies-as-switchable-presets-graded-by-default) | Each technique (rewrite, HyDE, rerank, a smarter retry) is one class behind a flag, and a preset is a named set of flags, so techniques are compared on the same questions without changing the graphs. A hard-wired pipeline would need a code change per experiment. |
| [Evaluation design](docs/decisions.md#evaluation-design) | A model that writes the test questions and grades the answers favours its own wording and inflates the score. Separate models write the cards, the questions, the answer keys and the grades; code refuses a run whose models clash; a noise floor decides what counts as a difference. See [How the evaluation questions were made](#how-the-evaluation-questions-were-made). |

## RAG strategies

Each RAG technique sits behind a flag and a preset is a named set of flags: `naive_2step` and
`hybrid_2step` (generate straight after search), `graded` (the default: hybrid search, an LLM
relevance check, one retry), `merged` (grade and answer in one call), `rewrite`, `hyde`, `rerank`,
`full`, `retry_rewrite` and `retry_hyde` (the retry changes the query), and `merged_simple`
(`merged` for simple sub-questions only): eleven in all. The recorded comparison below has ten of
them; `merged_simple` is left out because it differs from `merged` only on simple questions.
Choose one with `PIPELINE_PRESET`, `"preset"` in `POST /query`, the page's selector or Studio; costs and when each
helps are in [docs/rag-strategies.md](docs/rag-strategies.md).

Recorded once per cell on `gpt-5-nano` (eight questions, one per category, routing shared by every
preset; the checks are done by code, no model grades an answer):

| preset | behaviour as expected | expected documents cited | routing exact | median latency | LLM calls | cost per question |
|---|---|---|---|---|---|---|
| `naive_2step` | 6/8 | 5/6 | 7/8 | 7.9 s | 2.1 | $0.0008 |
| `hybrid_2step` | 6/8 | 5/6 | 7/8 | 6.0 s | 2.1 | $0.0006 |
| `graded` | 6/8 | 5/6 | 7/8 | 9.2 s | 4.1 | $0.0010 |
| `merged` | 8/8 | 5/6 | 7/8 | 8.6 s | 2.9 | $0.0009 |
| `rewrite` | 6/8 | 5/6 | 7/8 | 9.6 s | 4.0 | $0.0010 |
| `hyde` | 5/8 | 5/6 | 7/8 | 11.0 s | 5.4 | $0.0012 |
| `rerank` | 5/8 | 5/6 | 7/8 | 10.9 s | 5.5 | $0.0012 |
| `full` | 6/8 | 5/6 | 7/8 | 10.1 s | 5.4 | $0.0011 |
| `retry_rewrite` | 7/8 | 5/6 | 7/8 | 11.0 s | 4.1 | $0.0010 |
| `retry_hyde` | 6/8 | 5/6 | 7/8 | 8.1 s | 4.1 | $0.0009 |

`gpt-5-mini` on the same questions was not better (4 to 7 of 8 against 5 to 8) and about 2.6 times
slower; its routing decided more than the model did (3 of 8 exact against 7 of 8). This is **one
run per cell on cheap models, not a benchmark**; both tables and what they show are in
[docs/rag-strategies.md](docs/rag-strategies.md#the-recordings).

## Quality numbers

Measured on 2026-12-09 with the recommended settings of `.env.example`: `gpt-5.4-nano` for
generation and checking with reasoning effort `none`, `gpt-5.4-mini` (effort `low`) for routing and
conflict detection, `CONF_HIGH=0.75`.

| Measure | Result |
|---|---|
| Retrieval, hit@5 of the hand-written probes | technical 2/2, business 12/12, compliance 13/13 |
| Routing, 34 labelled questions (two runs) | exact match 88% and 94%, recall 91% and 96% |
| Routing guard, bar 0.50 (embedding calls only, `uv run poe calibrate-guard`) | catches 4 of 8 "rule in another domain" misses; adds a domain nobody needed to 4 of 34 questions; the similarities of needed and unneeded domains overlap |
| Conflict detection, 5 conflicts and 5 look-alikes | 2 of 5 found, 0 false positives |
| Confidence calibration, 29 questions | the highest score of an unanswerable question is 0.73 |

What the measurements show:

- **The demo runs on the smallest, fastest models** (`gpt-5-nano`, the Docker default and the
  notebook); the table above uses the recommended setup. Expect the demo to route and check
  conflicts somewhat worse than the table says.
- **Better routing gives better answers.** A stronger model for routing and conflict detection
  gave the largest gain: on both question sets the answers held more of the key facts (0.54 to
  0.67 on the 32 hardest questions, 0.57 to 0.62 on the generated set), and every out-of-scope
  question was refused. A stronger model writing the answers as well added nothing on top (0.64).
- **Reasoning effort matters as much as the model.** At the minimal effort, the classifier and the
  relevance check caused most failures on out-of-scope questions and on gaps in the documents.
- **Retrieval is not the bottleneck.** The probes find the right chunk in the top 5 in 27 of 27
  cases, and the generated questions gave the same retrieval score for every model setup.
- **Conflict detection is the weakest step** (2 of 5 planted conflicts found), partly because
  better routing answers some conflict questions from one document, so there is nothing to
  compare.
- **Unanswerable questions stay below the bar** for a high-confidence answer (0.73 against
  0.75).

Details, per model setup: [docs/evaluation.md](docs/evaluation.md) and
[decisions.md](docs/decisions.md#a-model-and-a-reasoning-effort-per-role).

### How the evaluation questions were made

Two kinds of questions are used. Hand-written ones (the retrieval probes, the 34 labelled routing
questions, the three assignment questions) are small and targeted. A larger generated set (`r2`,
85 questions) covers twelve question types: paraphrase, exact identifier, vague, multi-domain,
conflict, unanswerable, out of scope, procedural, cross-domain rule, numeric, negation and false
premise. It is built so that the system under test cannot have shaped it
([details](docs/evaluation.md#the-dataset-pipeline)):

1. **Cards.** A model reads each of the 42 documents and writes a short card in its own words: an
   abstract, the topics, what the document answers. A card that copies the document's wording is
   rewritten.
2. **Questions from the cards only.** A different model writes the questions from the cards and
   never sees a document, so it cannot copy the documents' phrasing (a question that shares the
   wording of its source makes keyword search look better than it is). It writes in the voice of
   named employees, and a quota table fixes how many questions of each type to write and which
   documents the multi-document and conflict questions are built from.
3. **Answer keys from the full documents.** A judge model reads the full text of the documents a
   question is about and decides the expected behaviour (answer, no evidence, conflict, out of
   scope), the supporting sections and the key facts. Code maps the sections onto real chunks and
   rejects one that does not exist. Where the judge and the question writer disagree, a person
   decides.
4. **Filters.** Code removes questions that share more than 70% of their words with the source
   text, near-duplicates (cosine similarity above 0.92), and questions that are too short or too
   long.
5. **Separation rules in code.** The question writer is neither the card model nor the model the
   system runs on, the judge is not the question writer, and the model that grades the system's
   answers is outside every measured setup. A run whose models clash is refused.

The set is already in use as a **provisional** dataset: 73 of the 85 questions, split into 50
development and 23 test questions. The other 12 wait for a person, because the judge found no
evidence for a question the writer meant to be answerable, and only a person can say which of
the two is wrong. The generated-set numbers above come from the 50 development questions, and
every report marks them provisional. A person still has to accept, correct
or reject each question; then the set is frozen as the final version, and the noise floor and the
regression baseline are measured again on it (see Limitations).

## Limitations

- **Routing can miss a rule that lives in another domain** and varies between runs; a stronger
  model is not automatically better routed. The routing guard catches about half of such misses
  on the labelled questions, and its similarity bar is calibrated on a small set (34 labelled
  questions, one embedding model), where needed and unneeded domains overlap. A lower reasoning
  effort trades answer checking for speed. Keyword ranking is full-text, not BM25.
- **The smallest model is unreliable at minimal reasoning effort.** gpt-5-nano at minimal effort
  sometimes treats an out-of-scope question as in scope, and at low effort sometimes reports a
  conflict between documents of different scope or answers a gap from loosely related
  documents. The scenario checks for these three cases run at the model's default effort.
- **Extra domains from the routing guard lead the small model to report false conflicts.** When
  the guard adds a domain, the conflict detector gets statements from more documents to compare,
  and `gpt-5-nano` sometimes calls two statements that agree a conflict. Scenario S38 shows it:
  audit logs are kept two years and searchable online for the first 90 days, which are two stages
  of one rule, and the small model reports them as contradicting. It fails in most runs and is
  shown as `KNOWN`, a declared limitation, not as `FAIL`. An added domain also caps the confidence
  at medium. So adding domains for recall should go with a stronger conflict detector and
  classifier (`gpt-5.4-mini` in the recommended configuration); the demo runs on `gpt-5-nano`.
  Not yet measured: the guard on and off over a question set with full answers, and S38 with the
  stronger detector (see [findings](docs/findings.md#8-extra-domains-from-the-routing-guard-lead-the-small-model-to-report-false-conflicts)).
- **The evaluation numbers are directions, not verdicts.** Models wrote and labelled the 85
  generated questions, and no person has checked them yet (`eval/review/r2.yaml`, every item
  `pending`): a wrong answer key counts a right answer as wrong. The model that grades the
  answers has not been compared with a person's grades yet (`eval/judge_check.yaml` is prepared,
  not filled in). So the set shows which setup is better, not how good one setup is. The strategy
  recordings ran each preset once; a model can answer the same question differently on a second
  run, so a difference of one question between presets is noise.
- **The documents are synthetic and small**, so no vector index is needed. Questions are
  independent: no multi-turn memory, no multi-hop reasoning across domains.
- **The admin key is one shared secret.** Feedback changes trust (a weight per document, and
  per domain through the offline review), never routing; a few mistaken `incorrect` flags can
  lower a document's weight until a person corrects the feedback or a new version is uploaded.
  The review's judge is a model that sees the logged trace, not the documents, and its quality
  is not measured yet; the notebook shows the effect of the weight it writes, not the review
  itself.
- **The strategy recordings were made before the routing guard**: every preset ran with the
  classifier's routing alone. A new recording differs only where the guard adds a domain.

## Documentation

[architecture](docs/architecture.md) (components, request lifecycle, protocol, storage, error
policy, patterns, security); [decisions](docs/decisions.md) (context, options, choice, why,
trade-off, when to revisit); [findings](docs/findings.md) (what we observed and what we changed, in
order, with the problems each change brought); [RAG strategies](docs/rag-strategies.md); [evaluation](docs/evaluation.md)
(dataset pipeline, metrics, noise floor, regression gate, status); [requirements](docs/requirements.md)
(each line of the assignment mapped to code, tests, notebook and documents);
[scenarios](docs/scenarios.md) (58 edge cases and security scenarios, each with its code and
tests); [development](docs/development.md) (commands, test layers, Studio, tracing); transcripts of
the strategy recordings: [`gpt-5-nano`](docs/demo-run.md), [`gpt-5-mini`](docs/demo-run-mini.md).
