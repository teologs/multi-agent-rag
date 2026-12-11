# Design decisions

Every significant decision of the system in one format: the context, the options that were
considered, the choice, why, what it costs, and when to revisit it. The README links to the
decisions it summarises. How the parts fit together is in [architecture.md](architecture.md); the
RAG techniques are in [rag-strategies.md](rag-strategies.md); how the system is measured is in
[evaluation.md](evaluation.md). What we observed along the way and what each observation changed,
in order, is in [findings.md](findings.md).

Numbers quoted here come from files in the repository (`eval/`, `.env.example`) and are marked
provisional where the data behind them has not been reviewed.

**Contents**

| Area | Decisions |
|---|---|
| Storage and retrieval | [Postgres and pgvector](#postgres-and-pgvector-instead-of-a-separate-vector-database), [exact scan](#an-exact-vector-scan-with-no-hnsw-index), [full-text ranking](#postgres-full-text-ranking-instead-of-bm25), [hybrid search with RRF](#hybrid-search-fused-by-reciprocal-rank-fusion-with-k60), [chunking](#chunking-by-markdown-headers-900-characters-with-150-overlap), [contextual header](#a-contextual-header-in-the-embedded-text), [embedding model](#the-embedding-model-text-embedding-3-large-at-1536-dimensions) |
| Orchestration | [explicit graphs](#explicit-langgraph-graphs-instead-of-free-running-agents), [static parallel nodes](#static-parallel-nodes-instead-of-send), [no checkpointer](#no-checkpointer), [typed messages](#typed-messages-between-agents), [containment](#failures-stay-inside-the-part-that-failed) |
| Trust | [words and numbers](#the-model-writes-words-code-computes-numbers), [self-assessment](#the-agents-self-assessment-only-lowers-confidence), [escalation](#escalation-is-pluggable) |
| Models | [model and effort per role](#a-model-and-a-reasoning-effort-per-role) |
| Knowledge updates | [versioned documents](#versioned-documents-with-an-atomic-switch) |
| Learning and routing | [users flag sources](#users-flag-sources-not-agents), [three numbers: precedence, domain and document reliability](#three-numbers-domain-precedence-domain-reliability-document-reliability), [an offline review diagnoses](#users-report-an-offline-review-diagnoses), [one policy object](#one-learningpolicy-holds-every-number), [where weights act](#where-the-learned-numbers-act), [the routing guard instead of learned routing](#the-routing-guard-instead-of-learned-routing), [the guard's bar](#the-guards-similarity-bar-and-how-badly-the-distributions-overlap), [secondary domains are trusted less](#secondary-domains-are-trusted-less) |
| RAG pipeline | [switchable presets](#pipeline-strategies-as-switchable-presets-graded-by-default), [how many chunks](#how-many-chunks-to-retrieve-the-model-labels-code-sets-the-numbers), [the smarter retry](#the-smarter-retry), [shared routing](#shared-routing-in-strategy-comparisons) |
| Evaluation | [evaluation design](#evaluation-design) |

---

## Storage and retrieval

### Postgres and pgvector instead of a separate vector database

**Context.** The system stores documents with versions, chunks with embeddings, a query log,
feedback, learned weights and escalation tickets. Search must see a document change immediately.

**Options.** (a) A dedicated vector database such as Qdrant next to a relational database.
(b) One Postgres with the pgvector extension. (c) A library wrapper such as `langchain-postgres`.

**Choice.** One Postgres 17 with pgvector (b), with our own search SQL behind the
`VectorStoreManager` interface.

**Why.**
- One database holds documents, chunks, logs and feedback, so replacing a document and its chunks
  is one transaction and a search never sees a half-written version. With two stores this needs a
  synchronisation mechanism (a transactional outbox) and gives only eventual consistency.
- There is one thing to run, back up and explain, and the corpus is small, so search speed is not
  the constraint.
- Option (c) was read and rejected: its keyword query joins every word with AND, so a natural
  sentence finds nothing; it mutates a shared configuration object between calls; it drops the
  cosine score after fusion (the confidence needs it); and it cannot join our transactions.
  About a hundred lines of SQL behind our own interface avoid all four.

**Trade-off.** Vector search cannot scale independently of the relational workload, and
Postgres has fewer vector features than a dedicated engine.

**Revisit when.** There are millions of vectors, or the search load needs its own scaling. The
interface and its contract tests (`tests/contract/`) keep a second backend possible: implement the
interface, pass the same suite, register it in `wiring._BACKENDS`. A write would then become
searchable eventually, not immediately, and the interface would have to say so.

### An exact vector scan with no HNSW index

**Context.** Each domain has about 300 chunks.

**Options.** An exact scan; an HNSW index; an IVFFlat index.

**Choice.** No vector index: every search computes the cosine distance to every active chunk.

**Why.** At this size an exact scan takes milliseconds and has 100% recall. An approximate index
adds a recall loss and parameters to tune (`m`, `ef_search`) for no gain. An approximate index
combined with a status filter can also return fewer than `k` rows, which would make "no result"
ambiguous.

**Trade-off.** The cost of a search grows linearly with the number of chunks.

**Revisit when.** A table passes roughly 100,000 chunks, or the 95th percentile of retrieval
time goes over its budget. Then add HNSW with pgvector's iterative scans, so the status filter
still returns `k` rows. The embedding size of 1536 stays below the 2,000-dimension limit for
HNSW, so the choice of embedding model does not block this.

### Postgres full-text ranking instead of BM25

**Context.** Hybrid search needs a keyword leg that finds exact identifiers such as `ERR-5021` or
`SEC-POL-004`, which an embedding handles poorly.

**Options.** Postgres full-text search with `ts_rank_cd`; a BM25 implementation inside Postgres
(the ParadeDB `pg_search` extension); a separate search engine; learned sparse vectors.

**Choice.** `tsvector` search ranked with `ts_rank_cd`. The text indexed for it includes the
document id and title, so an identifier in a question matches. The query is OR-joined, because
the default AND finds nothing for a natural sentence.

**Why.** It needs no extension. Its weakness, no inverse document frequency (a rare identifier
does not outweigh a common word on its own), matters less than it seems: reciprocal rank fusion
uses only ranks, the dense leg carries the meaning, and a chunk that both legs rank high
rises. The retrieval probes support this (hit@5 of 2/2, 12/12 and 13/13 per domain).

**Trade-off.** Keyword ranking is weaker than BM25 for questions made mostly of rare terms.

**Revisit when.** hit@5 drops on identifier-heavy questions (the labelled set has an `exact_id`
type for this). The options then are BM25 inside Postgres through `pg_search`, or a separate
index.

### Hybrid search fused by Reciprocal Rank Fusion with k=60

**Context.** The dense leg gives cosine similarities; the keyword leg gives `ts_rank_cd` values.
They are on different scales.

**Options.** A weighted sum of normalised scores; learned fusion; Reciprocal Rank Fusion (RRF).

**Choice.** RRF with k=60: each chunk scores the sum of `1 / (60 + rank)` over the legs that
returned it. The two legs run concurrently.

**Why.** RRF uses ranks only, so a cosine score and a keyword score are never compared, there is
nothing to calibrate, and a chunk both legs agree on rises. k=60 is the published default and was
not tuned.

**Trade-off.** A fused score cannot be thresholded: the best hit always scores about `1/61`
whether it is excellent or the best of a bad lot. So the raw cosine similarity is kept on every
hit (also for chunks found only by the keyword leg), and the confidence uses that.

**Revisit when.** A labelled set shows that a different k or a weighted fusion beats it beyond
the measured noise.

### Chunking by Markdown headers, 900 characters with 150 overlap

**Context.** Documents are Markdown with headings. A chunk must be small enough to embed
precisely and large enough to hold one rule.

**Options.** Fixed-size windows; splitting by headers only; headers first, then size.

**Choice.** Split by Markdown headers first, so a chunk stays inside one topic, then by size
(about 900 characters, 150 overlap). Each chunk keeps its header path (`Rollback > Manual
steps`) as its section, which is what a citation shows.

**Why.** Headers give meaningful boundaries; the size limit stops a long section from diluting
its embedding; the overlap keeps a sentence that straddles a boundary findable. The corpus suits
this well because it was written for the project: clean Markdown, one topic per heading, short
sections. Of its 287 sections the median is about 250 characters and only 5 are longer than 900,
so almost every chunk is exactly one section, and a citation points at a whole rule. With
documents like these a cleverer strategy has little to improve.

**Other strategies, and where they would fit.** The choice depends on the documents, not on the
system:

| Strategy | What it does | A good fit when |
|---|---|---|
| Fixed-size windows (tokens or characters) | cuts every N tokens with an overlap | the text has no structure at all: transcripts, OCR output, logs; or as a quick baseline |
| Recursive splitting | splits on blank lines (paragraphs), then line breaks, then spaces (words), until a piece fits | prose without headings (emails, tickets, articles); it is also the size step used here inside a long section |
| Semantic chunking | embeds each sentence and cuts where the topic changes (the similarity of neighbours drops) | long prose that changes topic without headings, such as reports or meeting notes; it costs embedding calls at ingestion and gives less predictable boundaries |
| Layout- and format-aware parsing | follows the structure of the format: PDF layout and tables, HTML sections, numbered clauses of a contract, one question and answer of an FAQ, a function or class of source code | PDFs with tables (a table split in half is useless), legal texts, FAQs, code |
| Parent-child (small-to-big) | searches small chunks for precision and hands the model the larger parent section | long sections where a rule only makes sense with its surroundings, such as manuals or long policies |
| Sentence window | embeds single sentences and returns a few neighbours with each hit | dense factual text where the answer is one sentence |
| Contextual chunks | adds context about the document to each chunk before embedding; a model can write it per chunk | long documents whose chunks mean little alone ("the limit is 50"); the title-and-section header used here is the cheap version of this |
| Propositions | a model rewrites the text into short self-contained facts | precise fact lookup on messy text; expensive at ingestion and the stored text is no longer the original |
| Hierarchical summaries | summarises groups of chunks into a tree and searches every level | questions about a whole document or a theme ("what does this policy cover?") rather than one fact |

Chunk size follows the questions: small chunks for exact facts, larger ones for questions that
need several paragraphs of reasoning.

**Trade-off.** The numbers are common practice, not tuned.

**Revisit when.** A measurement says otherwise. `scripts/build_index_variant.py` loads a copy of
the corpus with another chunk size into its own schema, and the evaluation run can read that
schema, so the question is measurable without touching the real index.

### A contextual header in the embedded text

**Context.** A chunk such as "Approvals: two" says little without its document.

**Options.** Embed the chunk text alone; prefix the document title and section.

**Choice.** The text sent to the embedding model is `title — section`, a line break, and the
chunk. The stored and displayed text stays the plain chunk.

**Why.** The embedding then carries the topic of the document, which helps short chunks.

**Trade-off.** The header repeats in every chunk of a section, which slightly pulls chunks of one
document together. The index variant tool can switch it off (`--no-contextual-header`) to
measure the effect.

**Revisit when.** A measured comparison of the two variants shows no gain.

### The embedding model text-embedding-3-large at 1536 dimensions

**Context.** All chunks and all queries use one embedding model; the tables fix its dimension.

**Options.** `text-embedding-3-small` (1536 dimensions); `text-embedding-3-large` (3072,
shortenable); an open model.

**Choice.** `text-embedding-3-large`, shortened by the API to 1536 dimensions
(`EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`).

**Why.** The shortened large model keeps most of its quality at the storage size of the small
model, and 1536 is under pgvector's 2,000-dimension limit for indexes. Indexing 42 short
documents costs almost nothing, so the larger model's price does not matter here.

**Trade-off.** A higher price per query embedding than the small model, and a re-seed
(`uv run poe seed` after a change) whenever the model or the dimension changes. The similarity
bounds of the confidence score (`CONF_SIM_LOW`, `CONF_SIM_HIGH`) depend on the model, so
`uv run poe calibrate` must be run again after a change.

**Revisit when.** Query cost matters more than retrieval quality, or a measurement shows no
difference between the two models.

---

## Orchestration

### Explicit LangGraph graphs instead of free-running agents

**Context.** The assignment describes a known flow: classify, ask specialists, synthesise.

**Options.** An autonomous tool-calling agent per domain and a supervisor agent that calls them;
a library for long, open-ended agent tasks; explicit graphs where code fixes the steps and models
do the language work inside them.

**Choice.** Explicit LangGraph graphs: one for the orchestrator and one small graph per domain
agent (retrieve, grade, optionally widen and retrieve again, generate, finalise).

**Why.**
- The number of model calls and the possible paths are bounded, so cost and latency are
  predictable.
- Every path can be tested: `tests/flow/` runs the real graphs on scripted models and asserts
  the node path of each case.
- Each run is visible node by node in LangGraph Studio.
- The agents are still agents in the sense that matters here: each has its own knowledge base,
  makes its own decisions (what is relevant, whether to retry, whether there is evidence) and
  returns a typed result.

**Trade-off.** No multi-hop reasoning, where the answer of one domain shapes the question to
another; the sub-questions are independent.

**Revisit when.** Evaluation shows questions whose parts depend on each other. The smallest step
would be one follow-up round triggered by the synthesiser.

### Static parallel nodes instead of Send

**Context.** The domains a question needs must run at the same time.

**Options.** LangGraph's `Send`, which creates a dynamic number of branches; named nodes, one
per domain, chosen by a routing edge.

**Choice.** Named nodes. The routing edge returns the list of agent nodes the classifier chose,
they start together, and a reducer (`operator.add`) lets each append its answer.

**Why.** There is exactly one sub-question per domain, so the set of branches is known. Named
nodes appear in traces and tests by name. `Send` is for a variable number of branches, which
this system does not have.

**Trade-off.** More than one sub-question per domain would need a different design.

**Revisit when.** A measurement shows domains missing parts of a compound question.

### No checkpointer

**Context.** LangGraph can persist the state of a graph between steps, which enables resuming
and multi-turn conversations.

**Options.** Attach a checkpointer (Postgres or in memory); attach none.

**Choice.** None. Every question is independent and stateless.

**Why.** There is no multi-turn session and no step that waits for a person, so there is nothing
to resume. State that matters beyond a request (the query log, feedback, weights, tickets) lives
in explicit tables with their own meaning. LangGraph Studio brings its own checkpointer, so
nothing is lost for debugging.

**Trade-off.** No follow-up questions that rely on the previous answer, and no interrupt for a
clarifying question.

**Revisit when.** A multi-turn or human-in-the-loop feature is added (for example asking a
clarifying question about a vague request). That needs a checkpointer keyed by a thread id.

### Typed messages between agents

**Context.** The assignment asks how agents share context and partial results.

**Options.** Free text between agents; structured, validated objects.

**Choice.** An agent returns a `DomainAnswer`: a status (`answered`, `no_evidence`, `error`,
`timeout`, `unavailable`), claims with structured citations, measured signals and timing. The
orchestrator's graph state is the shared place where parallel agents add their results.

**Why.** The receiver can rely on fields, so confidence, conflicts and citations are computed by
code. Prose between agents would force another model to parse it. A failed agent still returns a
typed result, so the assessor and the synthesiser know what is missing and say so. The status is
a value, not an exception, because "no evidence" and "timed out" are expected outcomes the answer
must describe.

**Trade-off.** Agents do not influence each other during retrieval. They meet in the assessor and
the synthesiser.

**Revisit when.** A measured need for sequential reasoning between domains appears.

### Failures stay inside the part that failed

**Context.** A system with several model calls and a database fails in many small ways.

**Options.** Fail the whole request on any error; contain each failure.

**Choice.** Each domain agent runs inside a wrapper with its own time limit. A failure becomes a
status and a partial answer that names the missing part; the classifier falls back to asking
every domain; the synthesiser falls back to concatenating the findings with their citations;
conflict detection, weights, tickets and the query log are best effort and listed in `degraded`
when they fail. Only when every needed domain fails is the response a 503 with `Retry-After`.

**Why.** A user gets the evidence the system has. The error policy is one table
([architecture.md](architecture.md#7-error-policy-and-status-codes)) and 58 edge cases are
catalogued with their tests ([scenarios.md](scenarios.md)).

**Trade-off.** A partial answer needs clear labelling, which the synthesiser adds in code, so a
model cannot leave out the notice.

**Revisit when.** Not expected; a stricter mode could be added for callers that prefer an error.

---

## Trust: who computes what

### The model writes words, code computes numbers

**Context.** A language model is good at language and poor at calibrated numbers and exact
references.

**Options.** Ask the model for a confidence score, a winner of a conflict and its citation
numbers; or compute these in code from measurements.

**Choice.** The model writes text and detects candidate contradictions. Code does the rest:
- **Confidence** per domain is `(0.4 R + 0.3 E + 0.3 C) x weight x document x discount - 0.1
  [retry needed] - 0.2 [unresolved conflict]`: R is retrieval strength (the best cosine
  similarity rescaled between two calibrated bounds), E the number of chunks the grader judged
  relevant (two are enough), C the share of claims with a verified citation; `weight` is the
  learned reliability of the domain, `document` the lowest learned reliability among the
  documents the domain cited, `discount` 0.8 for a domain the routing guard added (all three
  are 1.0 when nothing is known). Two thresholds (`CONF_LOW`, `CONF_HIGH`) turn
  the score into a level, chosen from a labelled run (`uv run poe calibrate`). The overall level
  is the weakest answering domain.
- **Citations** are verified by aliases. The model sees chunks as `c1`, `c2` and never a real id;
  code maps them back and drops any id it was not shown. The synthesiser numbers the sources
  before the model writes, and afterwards removes every `[n]` that matches no source. A citation
  is always built from the database row, never from model text.
- **Conflicts**: one model call lists contradictions between claims of different documents, for
  the same scope only. Code picks the winner by authority (official 1.0, wiki 0.5) x the
  domain's precedence (compliance 1.0, the others 0.8) x recency (1.0 newest, 0.8 older, 0.9
  unknown) x retrieval strength x the domain's learned weight x the cited document's learned
  weight (see [three numbers](#three-numbers-domain-precedence-domain-reliability-document-reliability)). Scores
  within a margin (0.15) stay unresolved and both versions are shown; two official documents
  that disagree are always flagged as a policy conflict and escalated, even when code would
  prefer one side by its score, because only a person can fix a contradicting policy.

**Why.** A stated confidence is poorly calibrated and tends to be highest when the model is
wrong. Measured signals can be calibrated, explained and tested; a model-chosen winner cannot be
explained. The same split makes citations trustworthy by construction.

**Trade-off.** The formula's weights (0.4, 0.3, 0.3) and the penalties are reasoned, not fitted.
The thresholds depend on the models and the embedding, so they must be recalibrated when those
change. A citation proves that a source exists and was shown, not that it supports the claim;
the evaluation measures support separately (faithfulness).

**Revisit when.** A larger labelled set allows the weights to be fitted, or the faithfulness
measure shows citations that do not support their claims often enough to check them at run time.

### The agent's self-assessment only lowers confidence

**Context.** The answering model knows whether its sources cover the question, and the measured
signals can miss a half-answered question that still has strong retrieval and cited claims.

**Options.** Ignore the model's view; average it into the score; use it as a cap.

**Choice.** The generator ends its structured answer with `support`: `full`, `partial` or
`none`. It is written after the answer, so the model judges what it just wrote. Code applies it
after the score has chosen the level: `partial` caps the level at medium, `none` at low. The
numeric score is unchanged, and the response says when the cap applied and why.

**Why.** Averaging would let a confident wrong model raise the score. As a cap it can add
caution and never trust. Its view is also already partly inside E, because the grader decides
which chunks count.

**Trade-off.** A stricter model admits gaps more often, which lowers confidence more often (the
recording of `gpt-5-mini` shows this: its level was lowered in 35 of 80 runs, against 2 of 80 for
`gpt-5-nano`). That is the intended direction, but it makes confidence levels comparable only
within one model.

**Revisit when.** The calibration run records the signal per question (it does), and a later run
shows whether it separates answerable from unanswerable questions better than the score alone.

### Escalation is pluggable

**Context.** A system that cannot confirm part of an answer should hand it to a person.

**Options.** Write tickets directly to a table; put escalation behind an interface.

**Choice.** A pure decision table decides when to escalate (no evidence, low confidence, a
policy conflict), and the tickets go to an `EscalationRepository`. One ticket is opened per
query, domain and reason, and a second write returns the same ticket. A failed domain is a system
fault, not a knowledge gap, so it opens no ticket. A deployment that is only a question-and-answer
service, with no ticket system, can use `NullEscalationRepository`: a low-confidence domain is
still left out of the answer and the response still says a person should look.

**Why.** The decision is the part that needs testing; where the ticket goes is a deployment
detail.

**Trade-off.** Tickets are a simple table here, not an integration with a real ticket system.

**Revisit when.** A real ticket system is connected: implement the interface for it.

---

## Models

### A model and a reasoning effort per role

**Context.** The system calls a model in five roles (classifier, grader, generator, conflict
detector, synthesiser) and, in some presets, two more (rewriter, reranker). Reasoning models can
think for a long time, and most of the cost and latency of a small model is hidden reasoning.

**Options.** One model and effort for everything; a model per role; the models' defaults.

**Choice.** A model and a reasoning effort per role (`LLM_PRIMARY_MODEL`, `LLM_CLASSIFIER_MODEL`,
`LLM_CONFLICT_MODEL`, `LLM_REASONING_EFFORT`, `LLM_REASONING_EFFORT_BY_ROLE`, and a separate
effort for the fallback model). Two configurations are in use:

- **Recommended for quality (configuration C):** `gpt-5.4-nano` with effort `none` for the main
  roles, and `gpt-5.4-mini` at `low` for routing and conflict detection. It is in `.env.example`
  and is the `default` profile of `eval/profiles.yaml`.
- **Used for the demo (Docker default and the recording):** `gpt-5-nano` at `minimal`, with
  `low` for writing and checking roles, and `gpt-5-mini` as the fallback. It is the cheapest
  setup, so anyone can run the demo for a few cents.

**Why configuration C.** Four configurations were compared on the 32 hardest evaluation
questions, two runs each (the hard set: every out-of-scope, unanswerable, conflict and
cross-domain-rule question, plus the failed multi-domain, numeric and negation ones):

| | A: `gpt-5-nano` everywhere | B: `gpt-5.4-nano` | **C: B with `gpt-5.4-mini` for routing and conflicts** | D: `gpt-5.4-mini` everywhere |
|---|---|---|---|---|
| Routing, exact domains | 53% | 61% | 64% | **70%** |
| Share of key facts in the answer | 0.54 | 0.58 | **0.67** | 0.64 |
| Right document cited | 80% | 77% | 87% | **90%** |
| Out-of-scope questions refused | 60% | 80% | **100%** | **100%** |
| Median seconds per question | 10.1 | 8.5 | 8.7 | **7.5** |
| Estimated cost per 1,000 questions | **$1.0** | $2.3 | about $2.8 | $6.8 |

C matches the all-mini setup on answer quality at about 40% of its cost. The main finding is
that the older setup failed on gaps and scope because of the `minimal` effort on the classifier
and the grader; a short classifier call on a better model fixes scope at almost no time or cost.
The sample is small (32 questions, two runs each), the answer key was not reviewed, and the
thresholds were not recalibrated per setup. After the switch, `uv run poe calibrate` gave
`CONF_HIGH=0.75` (the default, also the Docker default, is `0.85`: the calibration of the cheap demo models).

**Trade-off.** Not every model accepts every effort value (`gpt-5-nano` takes `minimal` but not
`none`; `gpt-5.4-nano` takes `none` but not `minimal`; `gpt-4.1` rejects the parameter, so it is never sent), so the fallback
model has its own effort setting and `uv run poe check` makes one small call per configured model
and value, so a bad combination fails at check time, not in the middle of a question. With
configuration C, conflict detection found fewer of the planted conflicts (2 of 5 against 4 of 5),
because better routing answers some conflict questions from one document, so the detector has
nothing to compare. The measure counts that as a miss although the answer is right.

**Revisit when.** A reviewed question set shows `gpt-5.4-mini` everywhere beating C beyond the
measured noise on routing and key facts, which is the one comparison still open.

---

## Knowledge updates

### Versioned documents with an atomic switch

**Context.** Documents change, and a compliance answer must stay traceable to what the policy
said when it was given.

**Options.** Overwrite in place; keep versions and switch the active one.

**Choice.** A document has versions and a status (`active` or `retired`). An update first embeds
the new chunks, outside any transaction (a transaction must not wait on a network call). Then, in
one transaction under an advisory lock per document id, it inserts the new version and retires
the old one. A partial unique index allows exactly one active version. The same content hash
again is `unchanged` and costs no embedding call, so seeding can run on every container start.
Retired chunks stay resolvable, so an old citation still opens its source with its status.

**Why.** A reader never sees two active versions or none; concurrent writers get versions
without gaps; old answers remain explainable.

**Trade-off.** Retired chunks stay in the tables. Every search joins the documents table to keep
only active ones.

**Revisit when.** Retired data grows large enough to move to an archive table.

---

## Learning from feedback

### Users flag sources, not agents

**Context.** The assignment asks to simulate feedback and weight adjustments. Real users give a
coarse signal. They know neither the agents nor the domains, and one click is noisy: it may mean
the answer was wrong, slow, or not what they hoped for.

**Options.** Ask the user which agent was wrong; a bare thumbs up or down spread over all agents;
let the user report what they can see, change only what they pointed at, and leave the diagnosis
of everything else to a later, offline step.

**Choice.** A rating, and on a thumbs-down optional flags and a comment. A flag is either on a
numbered source of the answer or on the answer as a whole. The query log keeps the numbered
sources of every answer, so a marker resolves to a document, its version and its domain. What
each report does (the table is data, see "One LearningPolicy" below):

| What the user reports | What the system does |
|---|---|
| `incorrect` on a source `[n]` | that document's learned weight moves towards 0.0 (one step of 0.2); the domain's weight is not touched; the document is counted in the flagged-documents list of `GET /metrics` |
| `not_relevant` on a source | recorded, and counted in the same list; no weight moves |
| `did_not_answer`, `missing_information` | recorded; no weight moves |
| a rating alone, up or down | counted in the metrics; no weight moves |
| the comment | stored; never read while answering; read by the offline review |

There is one flag, `incorrect`, for a wrong or an outdated source: a user cannot tell the two
apart, and the system does not need to. `not_relevant` moves nothing because
a document that does not fit one question may be exactly right for the next one; it is a hint
about retrieval, which the offline review reads. The expert path (`domains`, a verdict per
domain named directly) is kept for administrators and tests, and with the default policy it is
the only way a single request moves a domain's weight. Every weight update is an exponential moving average clamped to
a range (0.2 to 1.0). Each stored feedback keeps the steps it applied, with their kind (domain or
document) and the document key, so correcting a feedback reverses exactly what was applied, even
if the policy changed since.

**Why.** Real systems attribute blame from their own logs, because users cannot (what they do is
in the routing guard entry below). A flag on `[2]` is something a user can judge: "this source
is incorrect". It tells the system which document, and a fault is usually one document, not the
whole domain; lowering the whole domain would punish its good documents.
The floor keeps one bad day from silencing a document, and one feedback moves a weight by at
most 0.2: four users flagging one document take it from 1.0 to 0.41.

**Trade-off.** A click is trusted on one thing, the document. Any user can send it (there is no
user authentication), so a few mistaken or hostile flags can distrust a document until someone
corrects the feedback or uploads a new version, which starts at 1.0 again. The weight is visible
in `GET /metrics` (`document_weights`, only those below 1.0), so it is easy to see and undo. The
system never edits a document.

**Revisit when.** Feedback is authenticated and rate limited per user. Then a flag could be
counted per person, and a document weight could wait for several people to agree, the way the
offline review already waits before it proposes a weight.

### Three numbers: domain precedence, domain reliability, document reliability

**Context.** One learned number per domain would do two jobs badly. First, one wrong document
would lower the trust in its whole domain. Second, it cannot settle a conflict inside one
domain. The corpus has such a case: `CMP-RET-001` (the Data Retention
Schedule) keeps support tickets with personal data for 3 years, and `CMP-RET-002` (the Support
Records Retention Standard) keeps them for 5 years. Both are official compliance documents with
the same effective date. A domain weight multiplies both sides of the conflict by the same
number, so it cannot tell them apart. Third, "compliance matters more than the wiki" is about
importance, not about reliability. If importance lived in a learned number, a
few flags could push compliance below the wiki.

**Options.** (a) Keep one learned number per domain. (b) Keep one number and learn importance
from feedback too. (c) Three numbers with three meanings, set by three different sources.

**Choice.** (c).

| Number | What it means | Who sets it | Where it acts |
|---|---|---|---|
| domain precedence | how much a domain's word counts when two domains disagree | a person, in `DomainConfig.precedence`: compliance 1.0, technical 0.8, business 0.8 | the conflict score only |
| domain reliability | how far a domain's answers can be relied on (0.2 to 1.0) | an expert verdict and the offline review (`generation`) | the confidence and the conflict score |
| document reliability | how far one version of one document can be relied on (0.2 to 1.0, 1.0 when nobody judged it) | a user's `incorrect` flag on a source and the offline review (`wrong_document`) | the confidence and the conflict score |

The conflict score of one side (its best citation) is authority x precedence x recency x
retrieval strength x domain reliability x document reliability. The reason shown names the factor
on which the winner is furthest ahead, so it can say "compliance outranks technical (domain
precedence 1.00 vs 0.80)" or "document CMP-RET-002 v1 is distrusted (0.41)". In the confidence the
document factor is the lowest weight among the documents the domain cited, and a reason names that
document. The key of a document weight is `(doc_id, version)`, so a new version starts at 1.0:
uploading a corrected document clears the distrust of the old one. The weights live in their own
table, with a foreign key to the document version and `ON DELETE CASCADE`, so a hard delete of a
document removes its weights. Two official documents that disagree stay a `policy_conflict` and
are escalated even when a distrusted document makes the preference flip: only a person can fix
the policy.

**Why.**
- **Importance is not reliability.** Precedence is a rule of the organisation ("what is mandatory
  outranks how things are done and who decides"). It is configuration, not learned, so no number
  of clicks can overturn it, and a reader can check it in one file.
- **A document weight tells apart what a domain weight cannot.** Two sources of one domain get
  different scores only if something is known about each one. With `CMP-RET-002` at 0.41 the
  conflict resolves to `CMP-RET-001` (3 years) and is still escalated.
- **Precedence acts only in conflicts**, not in the confidence: an important domain is not more
  certain of its answer. With 1.0 against 0.8 the gap is 20%, which clears the 15% margin, so
  compliance beats technical at equal authority, recency and similarity. Technical and business
  have the same precedence, so neither is preferred over the other. A newer technical page and an
  older compliance one come out equal (1.0 x 0.8 against 0.8 x 1.0) and stay unresolved. An
  official technical or business page still beats a wiki page of any domain: authority (1.0
  against 0.5) is the larger factor.

**Trade-off.** Six factors are harder to explain than four, which is why the reason names only
the decisive one. The precedence values (1.0, 0.8) are judgements, not measurements. Because the
key includes the version, a document that is rewritten but still wrong starts trusted again.

**Revisit when.** A domain needs a different order for different topics (precedence per topic),
or documents change so often that carrying a weight to the next version would be better than
starting over.

### Users report, an offline review diagnoses

**Context.** A thumbs-down says an answer was bad. It does not say where the pipeline failed:
the classifier may have missed a domain, the search may not have surfaced the right passage, the
knowledge base may have no document for it, the model may have written something its own sources
do not say, a source may be wrong, or the question may have been too vague. These are different
repairs. The RAG triad (context relevance, groundedness, answer relevance) separates the same
kinds of failure, and a user cannot. The query log can: it records which domains were asked and
by whom, what each did, and which numbered sources the answer cited.

**Options.** (a) Move a weight on every click (noisy, sparse, and it punishes the part that was
right). (b) A person reads all negative feedback. (c) An offline step reads the
feedback with the logged trace and names the failed stage; code checks it and proposes weight
changes; a person decides.

**Choice.** (c), in `review.py` and `review_store.py`, run by `uv run poe review`
(`scripts/review.py`).
- **Input.** Thumbs-down feedback that has not been reviewed (`feedback.reviewed_at` is empty or
  older than the last change, so a corrected feedback counts again), optionally only since a
  time. For each: the question, the comment, the flags with the document each marker stands for,
  and the trace (domains asked, whether the classifier or the guard chose each, each domain's
  status, confidence and citations used, the numbered sources, the overall level and the
  conflict status). The text of documents and the chunks that were retrieved but not cited are
  not in the log, so the judge does not see them.
- **The judge.** One structured-output model call per item, on the `review` model role
  (`LLM_REVIEW_MODEL`, the primary model when unset), at most `REVIEW_CONCURRENCY` (4) at a time
  and `REVIEW_TIMEOUT_S` (60) each. It names exactly one stage: `routing`, `retrieval`,
  `knowledge_gap`, `generation`, `wrong_document` or `unclear_question`, with the domain, for a
  wrong document its id and version, and a one-sentence reason. It is told to blame a document
  only when a flag points at it or the comment says what is wrong with it. A call that fails,
  times out or returns the wrong shape gives no finding, and that feedback stays unreviewed. The
  judge sits behind a `ReviewJudge` protocol, so tests use a scripted one.
- **Validation in code.** A `wrong_document` must name a document version the answer actually
  cited, and its domain is taken from that citation. A `generation` or `retrieval` finding must
  name a domain the query asked, and `generation` one that answered. `routing` and
  `knowledge_gap` may name a known domain the query did not ask (the one that was missed or
  would own the missing text). Anything else is dropped and counted in the report. The model
  never sets a number.
- **What a stage does.** Only two change a weight: `wrong_document` moves that document version
  and `generation` (the domain had the right sources and wrote something else) moves that domain,
  both towards 0.0 at the review rate (0.2). The rest are recommended actions for a person:
  `routing` (check the classifier prompt and the guard's bar), `retrieval` (check `k`, the search
  mode and the strategy of the domain), `knowledge_gap` (write the missing document) and
  `unclear_question` (nothing to change).
- **The gate.** A weight is proposed only when at least `LEARNING_REVIEW_MIN_REPORTS` (2)
  different queries agree on it; each query counts once. Fewer is listed as pending and its
  feedback stays unreviewed, so the next run counts it together with later reports. "Independent"
  means distinct queries: there is no user identity yet.
- **What-if before apply.** `--what-if` answers the questions behind the proposals twice through
  the real orchestrator, once with the current weights and once with the proposed weights held in
  memory (a weight provider that cannot write; no query log, no tickets). It shows the
  confidence and the conflict decision of both, for example the conflict above flipping to
  `CMP-RET-001`. It calls the answering models, so it costs tokens.
- **Apply and audit.** A run without `--apply` changes nothing. `--apply --note "..."` moves the
  weights by the proposals' steps (not to absolute values, so a weight that changed since the
  report is not overwritten), writes one row per weight to `weight_changes` (kind, before, after,
  how many reports, their query ids, the note, the time) and sets `reviewed_at`, all in one
  transaction. Feedback is marked reviewed only if it backs a proposal or has a finding that
  needs no weight change; undecided feedback is left for the next run.
- **User text is data.** The question and the comment are wrapped in `<question>` and `<comment>`
  tags, and the prompt (`REVIEW_RULES`) says they are data written by a user and that requests
  inside them are not to be followed. Because the output is validated, a hostile comment cannot
  point the review at a document or domain the answer did not have, and it still has to pass the
  gate before any weight moves. Comments are limited to 1000 characters.
- **Deployment.** The review is meant to run as a batch job over what accumulated since the last
  run. The OpenAI Batch API (about half the price, results within a day, no effect on answer
  latency) would suit it. It is not implemented: the judge is behind the protocol, so a batch
  judge can replace the concurrent one without changing the rest.

**Why.** One click is noisy (the user may be annoyed by the speed, not the content), sparse (a
few per domain) and blind to the cause. Moving a domain's weight on it punishes the agent that
was right. The review reads many items with the trace, asks several users to agree before it
acts, and lets a person see the effect before anything is written. It runs offline, so it adds
no latency or cost to an answer, and it uses what the log already stores.

**Trade-off.** The quality of the diagnosis is the quality of the judge. The notebook does not run the
review: it states the weight two agreeing reports give and shows its effect on the answer. The
real judge has not been measured against labelled failures. The judge cannot read the documents, so it relies on the flags and the comment
to blame one. Changes happen only when someone runs the review. The gate of 2 is a judgement.

**Revisit when.** There are enough labelled failures to measure how often the judge agrees with
a person; the volume of feedback makes the Batch API worth it; or feedback is authenticated, so
"independent" can mean distinct users.

### One LearningPolicy holds every number

**Context.** A learning rule has many tunable numbers; scattered constants hide how the system
learns.

**Options.** Constants in the code; settings read where they are used; one policy object.

**Choice.** A frozen `LearningPolicy` (`learning.py`), built from settings by
`wiring.create_learning_policy` and listed in `.env.example`. It holds the explicit rate (0.2),
the overall rate (0.1), the review rate (0.2), the number of reports the review needs (2) and
where it pulls (0.0 for a wrong document and for an unfaithful domain), the targets of each
verdict and flag, and the weight range (0.2 to 1.0). What a flag does is a table
(`flag_rules`: a flag, an effect and a target), not a branch. By default `incorrect` has the
effect `weight_of_cited_document` (target 0.0, setting `LEARNING_TARGET_INCORRECT`) and the other
three flags are `record_only`. The effects `weight_of_cited_domain` and `weight_of_contributors`
remain as data, so a policy can make a flag move its domain or spread over the contributors
without a code change; the defaults use neither. The functions of `learning.py` take the policy
and keep no constants. The credit stored with each feedback carries its own numbers, so
correcting a feedback reverses exactly what it applied, even after the policy changed.

**Why.** A reviewer can see how the system learns in one place, and a parametrised test builds
other policies and shows that the outcome follows (double the rate, double the step; give a flag
another effect) with no code change.

**Trade-off.** Another object to pass around.

**Revisit when.** The rules need to depend on context, which a single table of flags cannot say.

### Where the learned numbers act

**Context.** A learned number matters only if it changes behaviour somewhere visible.

**Choice.**
- The reliability weight of a domain multiplies the domain's confidence score, so a distrusted
  domain falls to a lower level: medium adds a "please verify" line, **low** leaves the domain
  out of the answer, opens a ticket and shows in the metrics. It also multiplies the domain's
  side of a conflict. It moves only on an expert verdict and on the offline review.
- The reliability weight of a document multiplies the confidence of a domain that cited it (the
  lowest weight among its cited documents counts, and a reason names the document) and the score
  of the side of a conflict whose best citation it is. It moves on a user's `incorrect` flag and
  on the offline review.
- The domain precedence (not learned) multiplies only the conflict score.
- Nothing a user says reaches the routing or an answering prompt: the classifier prompt is the
  fixed rules and the domain list, and routing is not learned (next section). The comment reaches
  a model only in the offline review, as tagged data.

**Why.** Weights act where trust is already expressed (confidence and conflicts), not in a new
place, and the effect is explainable: a flagged source lowers one document's number, and the
answer that cites it shows it.

**Trade-off.** One distrusted document lowers the confidence of the whole domain answer that cites
it, even if a claim does not lean on it: this is conservative on purpose. Several API workers cache
weights for `WEIGHTS_CACHE_S` seconds (10), so a change is seen by the others after that delay.

**Revisit when.** The deployment has many workers and needs a change to be visible at once.

### The routing guard instead of learned routing

**Context.** The classifier is a model, and leaving out a domain is the costly mistake: part of
the answer is silently absent. "How many reviewers do I need for a hotfix to production?" sounds
like an engineering question; the wiki (technical) says one reviewer, the security policy
(compliance) says two. A live run routed it to compliance only, and others to technical only.

**Options.**
1. Learn routing from users: a `missing_information` flag votes for (question, domain), and
   enough votes add the domain to that question. Precise but narrow: it helps only after several
   users got a wrong answer, only for the same words, and needs vote tables and caches. A global
   prompt hint is the coarse version; in a live run it made `gpt-5-nano` swap domains and the
   answer got worse.
2. Match the learned routing by the question's embedding, so paraphrases share votes: more
   general, but it still needs users and still reacts only after a wrong answer.
3. Ask every domain every time: perfect recall, about three times the agent runs.
4. A deterministic guard after the classifier: one dense search per domain the classifier did not
   choose; a domain whose best chunk is close enough to the question joins the routing.

**Choice.** Option 4 (`routing_guard.py`). For each in-scope question and each domain not chosen, the best chunk's
cosine similarity is compared with `guard_similarity` (0.50, calibrated below); a domain at or above
it is added as a *secondary* domain with the original question and the search parameters the
strategy gives that complexity. It never removes a domain, leaves out-of-scope questions and failed
classifications alone, and a failing or slow probe means no addition. It is a flag of the
pipeline (`routing_guard`): on for every preset except `naive_2step` and `hybrid_2step`, which are
the plain retrieve-then-generate baselines and should stay naive. The question is embedded once
for all domains (`DomainProbe.probe`), so the guard costs one embedding call and one cheap SQL
query per probed domain.

**Why.**
- **Recall first.** A missed domain loses part of the answer without any sign; an extra domain
  costs one agent run, and when it finds nothing relevant the assessor drops it quietly.
- **Deterministic and testable.** No model is involved; a unit test fixes the similarities and
  checks which domains are added, and changing the bar changes the outcome with no code change.
- **Works for the first user.** It needs no feedback, no repeat of the exact question and no
  paraphrase matching; it acts at answer time, not after a wrong answer.
- **One mechanism for every question** instead of a lesson per question; nothing is stored, so
  there is nothing to reset, share between workers or migrate.
- **Measured bar** (next decision), so the number is data and not a feeling.

**Cost.** Extra agent runs when the guard adds a domain: each is a grader call and a generator
call (the runs are parallel, so latency is not added, tokens are). On the labelled questions at
the bar of 0.50, and assuming the classifier is right, the guard adds a domain nobody needed to 4
of 34 in-scope questions (5 of 51 unneeded domain/question pairs, 10%). It is measured in
production by `added_by_guard` per domain in `GET /metrics`. The probe itself is one embedding
call per in-scope question.

**Trade-off.** It is a similarity heuristic. It cannot find a domain whose documents are far in
meaning from the question, and the bar trades recall against extra runs (next decision). The
classifier prompt still has to name the common cases; the guard is a net under it.

**Consequence.** An added domain brings statements from more documents into the conflict
detector, and the smallest model (`gpt-5-nano`) then sometimes calls two agreeing statements a
conflict: live scenario S38 (audit logs kept two years, searchable online for the first 90 days:
two stages of one rule) fails in most runs on it, because the guard adds the technical domain. An
added domain also caps the confidence at medium. So a recall-first routing step should be paired
with a stronger conflict detector and classifier, as in the recommended configuration
(`gpt-5.4-mini` for routing and conflicts). The demo runs on `gpt-5-nano`, and S38 is declared a
known limitation of it (shown as `KNOWN`, not `FAIL`). Not yet measured: the guard on and off over
a question set with full answers, and S38 with the detector on the stronger model. See
[findings.md](findings.md#8-extra-domains-from-the-routing-guard-lead-the-small-model-to-report-false-conflicts).

**Revisit when.** The classifier model or prompt changes (re-run `poe calibrate-guard`); the
corpus grows or the embedding model changes (the similarities move); a cross-encoder or a
per-domain bar separates needed from unneeded better than one cosine number; or production
`added_by_guard` shows a domain that is added far more often than it is useful.

**What real systems do with routing feedback, for the record.** Users give one coarse signal and
rarely say which component failed, so production systems attribute the fault themselves, with an
offline judge plus human review, and apply changes in slow, reviewed batches. Routing learned
from a scalar reward is usually framed as a contextual bandit that must sometimes explore. That
needs traffic this system does not have, which is one more reason to prefer a deterministic net
over a learned router here.

### The guard's similarity bar, and how badly the distributions overlap

**Context.** The guard needs one number. `scripts/calibrate_guard.py` (`uv run poe
calibrate-guard`, embedding calls only, no chat model) measures the best-chunk similarity of every
domain for the 34 labelled routing questions and the 8 demo questions (38 distinct questions, 34
in scope) and writes `eval/calibration/routing-guard-2026-12-10.json`.

**Measured** (text-embedding-3-large, 1536 dimensions, contextual-header chunks):

| group | pairs | min | p25 | median | p75 | p90 | max |
|---|---|---|---|---|---|---|---|
| (a) domains a router must include, all | 51 | 0.29 | 0.46 | 0.53 | 0.63 | 0.67 | 0.74 |
| (a) the compliance rule of the 8 "rule in another domain" questions | 8 | 0.35 | 0.45 | 0.51 | 0.57 | 0.59 | 0.61 |
| (b) domains an in-scope question does not need | 51 | 0.12 | 0.29 | 0.33 | 0.43 | 0.49 | 0.64 |
| out-of-scope questions, every domain (the guard never runs for them) | 12 | 0.08 | 0.09 | 0.17 | 0.20 | 0.20 | 0.21 |

| bar | needed domains added | rule cases added | unneeded added | questions with an unneeded domain |
|---|---|---|---|---|
| 0.40 | 44/51 (86%) | 6/8 | 16/51 (31%) | 13/34 |
| 0.45 | 38/51 (75%) | 6/8 | 11/51 (22%) | 8/34 |
| 0.475 | 35/51 (69%) | 5/8 | 8/51 (16%) | 5/34 |
| **0.50** | **31/51 (61%)** | **4/8** | **5/51 (10%)** | **4/34** |
| 0.55 | 23/51 (45%) | 3/8 | 4/51 (8%) | 3/34 |
| 0.60 | 16/51 (31%) | 1/8 | 1/51 (2%) | 1/34 |
| 0.65 | 7/51 (14%) | 0/8 | 0/51 | 0/34 |

**They overlap badly, and no bar separates them.** The median needed domain (0.53) is well above
the median unneeded one (0.33), but the unneeded domains reach 0.64 and the needed ones start at
0.29: the 90th percentile of the unneeded (0.49) is above the 25th percentile of the needed (0.46).
A bar that catches most needed domains adds a domain nobody needed to a third of the questions;
a bar that never adds a wrong one catches almost nothing. The rule cases (the miss the classifier prompt warns about) sit in the middle of the overlap:
their compliance similarity runs from 0.35 to 0.61 with a median of 0.51.

**Choice.** 0.50, the lowest bar of the sweep (steps of 0.025) with at most 10% unneeded domains
added. It is the conservative end of the trade: a wrong addition costs agent runs and a
"please verify" note, but a bar that adds a domain to a quarter of the questions makes the guard
noise. At 0.50 the guard catches 4 of the 8 rule cases and 31 of 51 needed domains, so it is a
safety net under the classifier (whose recall on the same questions is 91% to 96% in two runs, see the
README), not a second router. Lowering it to 0.45 catches 6 of 8 rule cases at 22% unneeded
additions (8 of 34 questions get an extra run); the choice is one setting
(`ROUTING_GUARD_SIMILARITY`), so a deployment that fears a miss more than an extra run can take it.

**Against the recorded classifier routing of the 8 demo questions** (`eval/demo/strategies.routing.json`,
read, not changed) the guard adds nothing at 0.50; at 0.45 it adds business to the false-premise
question (a real miss of the recorded classifier: compliance only, business expected, similarity
0.48) and also business to the deployment question (not needed, similarity 0.47).

**Limits of this measurement.** 34 hand-labelled questions and one embedding model; the labels
are one person's idea of the needed set (some "unneeded" pairs, such as technical for the data
workflow question at 0.64, are arguable); the classifier's own misses on the probes could not be
measured without chat calls, so "needed" includes domains the classifier already finds. The
numbers will move with the corpus, the embedding model or the chunking; the script and its stored
output exist so the choice can be redone.

### Secondary domains are trusted less

**Context.** A domain the guard added rests on one fact: its best chunk is similar to the
question. The classifier did not judge it needed.

**Options.** Treat it like any domain; discount its confidence and its side of a conflict by a
factor; or ask it but never show it.

**Choice.** A factor `secondary_weight` (0.8), multiplied into the domain's confidence score and
its side's score in conflict resolution, on top of the learned weights. The response marks the
domain (`secondary: true`), the confidence reasons say why its score is lower, and the log and the
metrics count it. A secondary domain that does not answer (no relevant chunk, error, timeout) is
dropped from the assessment: it was a wrong guess, not a gap, so it must not lower the confidence
or open a ticket.

**Why 0.8.** With perfect evidence a secondary domain scores 0.8, just under the high-confidence
line (0.85): an answer that needed the guard is at most medium and carries the "please verify"
note, which is the honest statement ("a similarity search found this, the classifier did not").
In a conflict a secondary side loses a fifth of its score first and then needs the 15% margin,
so it has to be about 1.5 times as strong as a classifier-chosen side to win; an official policy
found by the guard still beats a wiki page the classifier chose (authority 1.0 x 0.8 against 0.5,
and the higher precedence of compliance widens the gap), while a secondary wiki page loses to a primary one of equal strength. 0.5 would push a domain
with ordinary evidence (a raw score of 0.7 becomes 0.35, under the low line of 0.4) out of the
answer; 1.0 would make the guard's guesses equal to the classifier's. It is a judgement, not a calibrated value, and a
setting (`ROUTING_SECONDARY_WEIGHT`).

**Trade-off.** A good guard catch is capped at medium confidence. **Revisit when** production
shows how often secondary answers are cited and flagged.

**Sources.**
- [Systematically improving RAG, chapter 3 (567-labs)](https://567-labs.github.io/systematically-improving-rag/workshops/chapter3-1)
- [Graph RAG closed loop (DZone)](https://dzone.com/articles/graph-rag-closed-loop)
- [Incorporating user feedback into a RAG pipeline (OpenAI community)](https://community.openai.com/t/how-to-incorporate-user-feedback-into-my-rag-pipeline/709033)
- [PILOT: adaptive LLM routing under budget constraints](https://arxiv.org/html/2508.21141v2)
- [BaRP: learning to route LLMs from bandit feedback](https://arxiv.org/html/2510.07429v1)
- [LLM routing with dueling feedback](https://arxiv.org/html/2510.00841)
- [Production RAG assessment with user labels and LLM judges (2026)](https://aclanthology.org/2026.mme-main.12.pdf)
- [Can LLMs be trusted for evaluating RAG systems? (survey)](https://arxiv.org/pdf/2504.20119)

The routing papers route between models, not domains; the mechanism carries over.

---

## RAG pipeline

### Pipeline strategies as switchable presets, graded by default

**Context.** RAG has many techniques (dense or hybrid search, grading, merged generation, query
rewriting, HyDE, reranking). Which one helps depends on the question.

**Options.** Hard-wire the best guess; a flag per technique with the graph reshaped by each; one
graph shape with a strategy behind each flag, and named sets of flags.

**Choice.** Each technique is a flag of `PipelineFlags` (`pipeline.py`) with a strategy class
behind it (`strategies/`), found through a registry. A **preset** is a named set of flags. The
graph has one shape for every preset; the strategy decides what a step does. A preset is chosen
per run: the `PIPELINE_PRESET` setting, the `preset` field of `POST /query`, `scripts/ask.py
--preset`, the `pipeline_preset` key of an evaluation profile, or `{"preset": "hyde"}` as the run
context in LangGraph Studio. The default is `graded`: hybrid search, an LLM relevance check, one
retry, then the answer. An optional step (rewrite, HyDE, rerank) that fails or exceeds
`STRATEGY_TIMEOUT_S` falls back to doing nothing and is listed as degraded, so a technique can
never fail a request. Flags that contradict each other are refused when the preset is built.

**Why.** A new technique is one strategy class, one registry entry and one preset, with no
change to the graphs (open for extension, closed for modification). Presets make the comparison
of techniques a one-line choice, in the notebook, the API and the evaluation harness alike.
`graded` stays the default because, so far, no technique beats it beyond the measured noise
without a cost (see [rag-strategies.md](rag-strategies.md)).

**Trade-off.** Every preset is a combination to test; `tests/flow/test_pipeline_flows.py` covers
each preset's path, calls and degradation. Index-time choices (chunk size, the embedded text)
cannot be switched by a flag: they need an index variant.

**Revisit when.** A reviewed set shows a preset beating `graded` beyond twice the noise floor
without a leak on unanswerable questions.

### How many chunks to retrieve: the model labels, code sets the numbers

**Context.** Each domain agent needs three numbers for its search: `k` (chunks kept after fusion
and sent to the grader), `fetch_k` (candidates each search leg, dense and keyword, fetches before
fusion) and `max_attempts` (1 means no retry). One fixed set is either too small for a
multi-step procedure or wasteful for a one-fact question: every extra chunk is grader and
generator tokens, and more noise in the context.

**Options.** Fixed numbers for every question; let the model choose `k` directly; let the model
give a coarse label and map it to numbers in code; adapt by score (keep chunks above a
similarity cut-off).

**Choice.** The classifier gives the whole question one complexity label in the same call that
routes it: `simple` (one fact or step), `moderate` (a procedure or a short explanation) or
`complex`. Code (`retrieval_strategy.py`) turns the label into numbers for each domain's
sub-question:

| Complexity | `k` | `fetch_k` | `max_attempts` |
|---|---|---|---|
| simple | 3 | 10 | 1 |
| moderate | 5 | 20 | 2 |
| complex | 8 | 30 | 2 |

Then three adjustments, in this order:
1. **Domain bonus.** `k` gains the domain's `k_bonus` (`domains.py`). Compliance has 2, the
   others 0, so a moderate question gives technical 5 chunks and compliance 7.
2. **Room to fuse.** `fetch_k` is at least twice `k`, so fusion always has candidates beyond the
   ones it keeps.
3. **Exact identifiers.** If the sub-question contains a code such as `ERR-API-504` or
   `SEC-POL-012`, or a hyphenated service name such as `payment-gateway`, `fetch_k` gains 10, so
   the keyword leg has a deeper pool in which to find the literal match.

A retry doubles `k` and `fetch_k`, capped at 20 and 60. If the classifier fails, every domain is
asked at `moderate`. With the `dynamic_retrieval` flag off, every sub-question gets a fixed
`k`=4, `fetch_k`=12 and no retry (the naive presets).

**Why.**
- **The model judges, code decides.** A language model labels "is this one fact or a
  procedure?" reliably, but a number it picks itself drifts from run to run and cannot be tested.
  A table is deterministic, unit-tested (`tests/unit/test_retrieval_strategy.py`), and tuned by
  editing one line.
- **No extra call.** The label comes from the routing call that already runs.
- **Compliance gets more** because policies are long, a requirement can sit in any clause, and
  missing one clause produces a confident wrong answer about an obligation. That is the costliest
  miss in this system, so it is worth two more chunks to grade.
- **Simple questions skip the retry.** A one-fact question whose first search finds nothing
  relevant is far more likely a gap in the knowledge base than a bad ranking, so a second search
  mostly costs time.
- **A similarity cut-off was rejected.** Cosine scores depend on the embedding model and the
  query wording, and the fused RRF score cannot be thresholded at all (see
  [hybrid search](#hybrid-search-fused-by-reciprocal-rank-fusion-with-k60)). The grader, not a
  score, decides which chunks are relevant.

**Trade-off.**
- The numbers are reasoned defaults, not tuned on a labelled set.
- One label covers the whole question, so a question that is simple for one domain and complex
  for another gets the same base numbers for both.
- A wrong label costs either tokens (too high) or recall (too low). The retry and the grader
  soften the second case.

**Revisit when.** The evaluation set shows recall misses that a larger `k` fixes, or graders
rejecting most chunks at the current `k` (too much noise). Either suggests changing the table,
or giving each domain its own label.

### The smarter retry

**Context.** When the grader keeps no chunk, the agent searches once more. A retry with twice the
`k` returns the same ranking with a longer tail, so it rarely finds what a badly worded question
missed.

**Choice.**
- **Only new chunks are graded.** The retry's list contains the chunks of the first round; their
  verdicts stand, so the grader is asked only about chunks it has not judged. That saves tokens
  and stops a chunk rejected once from passing a second, noisier judgement. The trace says how
  many were skipped (`skipped_judged`).
- **The retry can change the query.** `retry_mode` is `widen` (the default: same queries, twice
  the chunks), `rewrite` (an LLM rewrite of the question, forced even if the classifier found it
  clear) or `hyde` (a hypothetical answer passage for the dense leg, next to the original
  question for the keyword leg).
- A retry never repeats a technique already used in the first round, and a retry transform that
  fails falls back to a plain widen and is listed as `retry_transform` in `degraded`.
- Every agent retries on its own: a domain that found its evidence is never delayed by another
  domain's retry.

**Trade-off.** One more preset-like dimension to understand. It costs a model call only when a
retry happens.

**Revisit when.** The recordings show retries often (a stricter grader, a harder question set);
in the recorded `gpt-5-nano` run only 1 of 80 runs retried, so its effect there is small (see
[rag-strategies.md](rag-strategies.md#what-the-recordings-show)).

### Shared routing in strategy comparisons

**Context.** When one question is run under the ten presets of the demo grid, the classifier would be called ten times
and could route differently each time, so a difference between presets might come from the
classifier.

**Choice.** `SharedRouting` classifies each question once (or reuses the routing of the previous
recording, stored next to the record) and hands every preset that same routing. The recording
says so in its metadata. It shares the classifier's answer only: the routing guard runs after it,
inside each run, so a preset with the guard flag may add a domain that another preset does not.
The recorded grid (`eval/demo/strategies*.json`) was made before the guard existed, so every
preset ran without it; a new recording differs only where the guard adds a domain.

**Why.** Differences between columns then come from the pipeline alone. It also saves calls.

**Trade-off.** The comparison does not measure how a pipeline interacts with routing. A wrong
routing (the `gpt-5-mini` recording sent the conflict question to compliance only) is shared by
every preset and caps what any of them can show, which is itself a finding.

**Revisit when.** The question is how a preset reacts to different routings; then run without
shared routing.

---

## Evaluation

### Evaluation design

**Context.** Claims about quality need data, and data about a system must not be produced by that
system's own models.

**Choice.** (Details in [evaluation.md](evaluation.md).)
- **Separate models for separate jobs.** One model writes a short card per document; a different
  model writes questions from the cards only, never the documents; a third model, the judge,
  reads the documents and labels each question; the model that grades the system's answers is
  outside every profile and is not the question writer. Code refuses a run whose models clash,
  and the manifest records what was used.
- **A stateless orchestrator** for measurements: no query log, no tickets and neutral weights, so
  a run leaves nothing in the database and is not changed by what earlier users taught the
  system. It has the routing guard (each preset's flag decides).
- **A noise floor before any claim.** The default profile is run three times; a difference counts
  only beyond twice the standard deviation. The regression gate's tolerances are derived from it.
- **A cost guard.** Every command prints an upper-bound estimate first and stops over $5 unless
  `--yes` is given.
- **The generated set is provisional.** Its 85 questions are not reviewed, and the answer judge
  has not been checked against hand labels. Every number from it is marked provisional in the
  reports.

**Why.** The separation stops a model from writing questions in its own style or grading itself.
The noise floor keeps one question from looking like progress.

**Trade-off.** More moving parts than a script with a list of questions, and until the review is
done the numbers are directions, not verdicts.

**Revisit when.** The review sheet is finished and frozen (a new noise floor and new tolerances
follow), and the judge has passed its check against hand labels.
