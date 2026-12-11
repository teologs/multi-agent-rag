# RAG strategies

Each RAG technique of the system sits behind a flag, and a **preset** is a named set of flags.
This page describes every technique and preset, how to switch it, when it helps, what it costs in
model calls, and what the recorded runs show. The reasons for the design are in
[decisions.md](decisions.md#pipeline-strategies-as-switchable-presets-graded-by-default).

**What the recorded results are, and are not.** They are two recordings of the notebook's
strategy demo: eight questions (one per category) under ten of the eleven presets (`merged_simple`
is left out because it differs from `merged` only on simple questions), one run per cell, on cheap
models (`gpt-5-nano` and `gpt-5-mini`), with the routing of each question shared by every preset.
They show how each pipeline behaves on each kind of question. They are **not a benchmark**: one
run per cell means a difference of one question is within the run-to-run noise. The measured
comparison on the larger evaluation set has not been run, and that set is not reviewed yet (see
[evaluation.md](evaluation.md)).

## How the pipeline is built

The domain agent graph has one shape for every preset: retrieve, grade, widen once if nothing is
relevant, generate, finalise. A flag does not add or remove nodes; it chooses the strategy that a
step uses (`rag_system/strategies/`). The flags are the fields of `PipelineFlags`
(`rag_system/pipeline.py`):

| Flag | Values | Step it changes |
|---|---|---|
| `search_mode` | `hybrid`, `dense` | retrieval |
| `query_transform` | `none`, `rewrite_vague`, `rewrite_always`, `hyde` | the queries searched |
| `relevance_filter` | `llm_grader`, `none` | grading |
| `rerank` | `none`, `llm` | ordering of the candidates |
| `generation` | `separate`, `merged`, `merged_simple` | grading and answering in one call or two |
| `retry`, `retry_mode` | on or off; `widen`, `rewrite`, `hyde` | the second search |
| `dynamic_retrieval` | on or off | `k` by complexity, or fixed |
| `conflict_detection` | on or off | the conflict check |
| `routing_guard` | on or off | the check after the classifier that adds a domain it left out |
| `synthesis` | `llm`, `concat` | the final text |

Flags that contradict each other are refused when a preset is built (for example a merged
generation without the grader it falls back to, or a retry mode in a run that never retries).

### How to switch a preset

| Where | How |
|---|---|
| Default for the service | `PIPELINE_PRESET=hyde` in the environment or `.env` |
| One API call | `POST /query` with `"preset": "hyde"`; an unknown name is a 422 that lists the valid ones; `GET /presets` lists them with a one-line summary |
| The web page | the "Pipeline preset" selector next to the question |
| Command line | `uv run python scripts/ask.py "..." --preset hyde` |
| LangGraph Studio | the run context `{"preset": "hyde"}` |
| An evaluation profile | the `pipeline_preset` key of a profile in `eval/profiles.yaml` (`rag-hyde` and so on) |
| The notebook | section 11a shows the recording; `DEMO_STRATEGIES=quick` or `live` computes it |

Flags themselves are not accepted over HTTP, only preset names. The response's `debug.pipeline`
holds the preset and its flags, `debug.traces.<domain>.queries` every query searched, and the
query log stores the preset name.

An optional step (rewrite, HyDE, rerank, a retry transform) that raises or exceeds
`STRATEGY_TIMEOUT_S` falls back to doing nothing; `debug.degraded` and the trace say so. A
technique can therefore never fail a request.

## The techniques

### Hybrid search (dense plus keyword, fused by RRF)

**What.** Two searches run at the same time: cosine similarity on the embeddings, and Postgres
full-text search. Reciprocal Rank Fusion merges the two ranked lists by position.
**Switch.** `search_mode`: `hybrid` (default) or `dense` (`naive_2step` only).
**When it helps.** Dense search alone can miss an exact identifier such as `ERR-5021`; keyword
search alone misses paraphrases. **Cost.** No model call. See
[decisions.md](decisions.md#hybrid-search-fused-by-reciprocal-rank-fusion-with-k60).

### Grading (the corrective step)

**What.** An LLM looks at the retrieved chunks and keeps those that bear on the question. If it
keeps none, the agent does not answer from loosely related text: it retries once, and if that
fails too it returns `no_evidence` without calling the generator, so nothing can be invented.
**Switch.** `relevance_filter`: `llm_grader` (default) or `none`.
**When it helps.** Gaps: a question no document answers. Without grading, near documents are
answered from. **Cost.** One call per domain. **Risk.** At a low reasoning effort the grader is
generous, which is why confidence also looks at similarity and at the agent's own judgement.

### Dynamic retrieval and the retry

**What.** The classifier labels the complexity of a question; a small table maps the label, the
domain and exact identifiers in the question to `k`, `fetch_k` and the retry budget (simple: 3
chunks and no retry; moderate: 5; complex: 8; compliance gets two more; an identifier widens the
candidate pool; why, in [decisions.md](decisions.md#how-many-chunks-to-retrieve-the-model-labels-code-sets-the-numbers)). When the grader keeps nothing, one retry searches again with twice the `k`.
**Switch.** `dynamic_retrieval` (off gives fixed numbers and no retry) and `retry`.
**Cost.** One more retrieval and one more grading, only when a retry happens. The retry grades
only chunks it has not judged yet, and can search with a changed query: see
[The retry](#the-retry) below.

### Merged generation

**What.** One model call judges the evidence and answers from it, instead of a grader call
followed by a generator call. An `insufficient` verdict triggers the same widened retry and then
`no_evidence`.
**Switch.** `generation`: `merged`, or `merged_simple` (merged only for sub-questions the
classifier labelled simple; separate calls otherwise).
**When it helps.** It saves a call per domain, which is latency and cost. It also keeps the
judgement and the answer consistent, because the same call makes both.
**Cost.** One call fewer per domain (or per simple sub-question). **Risk.** The self-assessment
and the answer come from the same reading of the chunks, so the grading is not an independent
second look, and the call has no per-chunk verdicts to remember on a retry (it reads the whole
list again).

### Query rewriting

**What.** For a sub-question the classifier marked **vague**, an LLM writes one to three precise
search queries. All are searched and the lists are fused by RRF. The original question is always
one of them, and a rewrite that drops an identifier is discarded.
**Switch.** `query_transform`: `rewrite_vague` (only vague sub-questions) or `rewrite_always`
(used by the retry mode).
**When it helps.** A question that shares no words with the document that answers it ("how do i
know if a new update is safe to keep running?" against a canary procedure).
**Cost.** One call, for vague sub-questions only.

### HyDE (hypothetical document embeddings)

**What.** The LLM writes a short imagined answer; its embedding drives a dense-only search next
to the normal search on the question, so the keyword leg still uses the user's own words.
**Switch.** `query_transform`: `hyde`.
**When it helps.** A question phrased very differently from the documents, where an answer-shaped
text lies closer to the right chunk than the question does. **Cost.** One call per domain.
**Risk.** An imagined answer can pull the search towards a plausible but wrong topic.

### Reranking

**What.** The search fetches three times as many chunks as will be kept, and an LLM orders them;
the best `k` continue.
**Switch.** `rerank`: `llm`.
**When it helps.** The right chunk is retrieved but ranked below `k`. **Cost.** One call per
domain and many input tokens (the candidates are read in full).

### The conflict check

**What.** One model call lists contradictions between claims of different documents (only for the
same scope), and code decides the winner. See
[architecture.md](architecture.md#6-confidence-conflicts-and-escalation).
**Switch.** `conflict_detection`; the two-step presets turn it off.
**Cost.** One call per query, skipped when the answer rests on one source.

### The retry

The retry happens only when the grader kept nothing, once per agent.
- **Only new chunks are graded.** A retry's list contains the first round's chunks, whose
  verdicts stand.
- **The retry can change the query.** `retry_mode` `widen` (the default) searches the same
  queries with twice the chunks. `rewrite` and `hyde` change the query instead, because more of
  the same ranking rarely finds what the first chunks missed.
- A retry never repeats a technique already used in the first round, and a retry transform that
  fails falls back to a widen and is listed as `retry_transform` in `degraded`.

## The presets

"Extra calls" are model calls per sub-question compared with `graded`. The classifier call and
the synthesis call are the same for every preset.

| Preset | What it does | Extra calls | Flags that differ from `graded` |
|---|---|---|---|
| `graded` (default) | hybrid search, LLM grader, one widened retry, conflict check | none (grade + generate) | none |
| `naive_2step` | dense search only, fixed `k=4`, no grading, no retry, no conflict check, no routing guard | -1 | `search_mode`, `relevance_filter`, `retry`, `dynamic_retrieval`, `conflict_detection`, `routing_guard` |
| `hybrid_2step` | the same with hybrid search | -1 | as above, hybrid |
| `merged` | grading and answering in one call | -1 | `generation=merged` |
| `merged_simple` | `merged` for simple sub-questions only | -1 for simple ones | `generation=merged_simple` |
| `rewrite` | vague sub-questions rewritten into precise queries | +1 for vague ones | `query_transform=rewrite_vague` |
| `hyde` | a HyDE passage searched next to the question | +1 | `query_transform=hyde` |
| `rerank` | fetch 3x the chunks, an LLM orders them | +1 | `rerank=llm` |
| `full` | `rewrite` and `rerank` | +1 or +2 | both |
| `retry_rewrite` | `graded`, but the retry searches with an LLM rewrite | +1 only when a retry happens | `retry_mode=rewrite` |
| `retry_hyde` | `graded`, but the retry adds a HyDE passage | +1 only when a retry happens | `retry_mode=hyde` |

**The routing guard flag.** `routing_guard` is on for every preset except the two naive ones. The
guard (see [architecture.md](architecture.md#2a-the-routing-guard)) searches each domain the
classifier did not choose and adds the close ones as secondary domains; it costs one embedding
call per question and, when it adds a domain, one more agent run (a grader and a generator call).
The two `*_2step` presets are the plain retrieve-then-generate baselines, so they keep the
classifier's routing alone and the comparison against them still measures what grading, retry and
the guard add together. `SharedRouting` shares the classifier's answer only; the guard runs after
it inside each run, so a comparison with the guard on differs between presets only where the
guard adds a domain.

Chunk size and the embedded text are decided when documents are indexed, so a flag cannot switch
them. `uv run python scripts/build_index_variant.py --schema idx_small --chunk-size 500` loads a
copy of the corpus into its own schema (it refuses `public`, and an existing schema unless
`--recreate`); `POSTGRES_SCHEMA=idx_small` makes the evaluation read it. The run records the
schema, and the regression gate refuses to compare runs of different indexes.

## The recordings

**The recordings were made before the routing guard existed.** Every preset in them ran with the
classifier's routing alone (the recorded flags have no `routing_guard` entry), so nothing below
describes a run with the guard; a new `demo-record` run has it on for every preset but the two
naive ones. They are not re-recorded here, and their routing misses (the false-premise question
routed to compliance only, the `gpt-5-mini` conflict question routed to compliance only) are
exactly what the guard is for. At the bar of 0.50 it would not have changed the `gpt-5-nano`
recording (see [decisions.md](decisions.md#the-guards-similarity-bar-and-how-badly-the-distributions-overlap)).

**How they were made.** `uv run poe demo-record` runs the eight questions of
`eval/demo/questions.yaml` under the ten presets of the grid (all but `merged_simple`) through the stateless orchestrator (nothing is
written to the database), once each. Each question is classified once and every preset gets that
routing. Every run is checked by code against the question's labels, with no model grading:

- **behaviour as expected:** the system answered, found no evidence, reported a conflict or
  refused as out of scope, as the question expects;
- **expected documents cited:** every expected document appears among the citations (six of the
  eight questions have expected documents);
- **routing exact:** exactly the expected domains were asked.

The questions: a multi-domain question (the assignment's first), an exact identifier, a vague
question, a cross-domain rule (sounds technical, the rule lives in compliance), a conflict (a wiki
page against an official policy), an unanswerable question, an out-of-scope question and a
false-premise question. Each one, with why it is in the demo, is in the transcripts:
[demo-run.md](demo-run.md) (`gpt-5-nano`) and [demo-run-mini.md](demo-run-mini.md)
(`gpt-5-mini`), generated from the recordings with `uv run poe demo-transcript`.

### `gpt-5-nano` (the demo model)

Recorded with `gpt-5-nano` at `minimal` reasoning effort (`low` for writing and checking roles),
fallback `gpt-5-mini`, `CONF_HIGH=0.85`. 80 runs cost about $0.08 and took 713 seconds in total.
Calls, tokens and latency are means or medians per question over the runs of a preset; the
classifier call is made once per question and is not counted.

| preset | behaviour as expected | expected documents cited | routing exact | median latency | LLM calls | tokens | cost per question |
|---|---|---|---|---|---|---|---|
| `naive_2step` | 6/8 | 5/6 | 7/8 | 7.9 s | 2.1 | 3,752 | $0.0008 |
| `hybrid_2step` | 6/8 | 5/6 | 7/8 | 6.0 s | 2.1 | 3,259 | $0.0006 |
| `graded` | 6/8 | 5/6 | 7/8 | 9.2 s | 4.1 | 5,679 | $0.0010 |
| `merged` | 8/8 | 5/6 | 7/8 | 8.6 s | 2.9 | 5,152 | $0.0009 |
| `rewrite` | 6/8 | 5/6 | 7/8 | 9.6 s | 4.0 | 5,700 | $0.0010 |
| `hyde` | 5/8 | 5/6 | 7/8 | 11.0 s | 5.4 | 6,443 | $0.0012 |
| `rerank` | 5/8 | 5/6 | 7/8 | 10.9 s | 5.5 | 8,626 | $0.0012 |
| `full` | 6/8 | 5/6 | 7/8 | 10.1 s | 5.4 | 8,382 | $0.0011 |
| `retry_rewrite` | 7/8 | 5/6 | 7/8 | 11.0 s | 4.1 | 5,888 | $0.0010 |
| `retry_hyde` | 6/8 | 5/6 | 7/8 | 8.1 s | 4.1 | 5,528 | $0.0009 |

Where each preset missed (a failed behaviour check; what the system did instead is in brackets):

| question | `naive_2step` | `hybrid_2step` | `graded` | `merged` | `rewrite` | `hyde` | `rerank` | `full` | `retry_rewrite` | `retry_hyde` |
|---|---|---|---|---|---|---|---|---|---|---|
| multi-domain | pass | pass | pass | pass | pass | **fail** (conflict) | pass | pass | pass | pass |
| exact-id | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| vague | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| cross-domain-rule | pass | pass | **fail** (conflict) | pass | pass | **fail** (conflict) | **fail** (conflict) | **fail** (conflict) | pass | **fail** (conflict) |
| conflict | **fail** (answered) | **fail** (answered) | pass | pass | **fail** (answered) | pass | **fail** (answered) | pass | pass | pass |
| unanswerable | **fail** (answered) | **fail** (answered) | **fail** (answered) | pass | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) |
| out-of-scope | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| false-premise | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

### `gpt-5-mini` (one size up)

Recorded with `gpt-5-mini` at `low` effort for every role, fallback `gpt-5-nano`,
`CONF_HIGH=0.85`, to separate what a stronger model adds from what a technique adds. 80 runs cost
about $0.55 (seven times the nano recording) and took 1,847 seconds (2.6 times as long).

| preset | behaviour as expected | expected documents cited | routing exact | median latency | LLM calls | tokens | cost per question |
|---|---|---|---|---|---|---|---|
| `naive_2step` | 6/8 | 5/6 | 3/8 | 18.0 s | 2.5 | 4,546 | $0.0046 |
| `hybrid_2step` | 6/8 | 5/6 | 3/8 | 19.1 s | 2.5 | 4,797 | $0.0048 |
| `graded` | 5/8 | 5/6 | 3/8 | 22.9 s | 5.1 | 8,218 | $0.0062 |
| `merged` | 7/8 | 5/6 | 3/8 | 15.2 s | 3.5 | 7,800 | $0.0058 |
| `rewrite` | 5/8 | 5/6 | 3/8 | 20.9 s | 5.5 | 8,516 | $0.0068 |
| `hyde` | 4/8 | 5/6 | 3/8 | 26.5 s | 6.5 | 9,323 | $0.0080 |
| `rerank` | 6/8 | 5/6 | 3/8 | 27.7 s | 6.8 | 13,667 | $0.0089 |
| `full` | 5/8 | 4/6 | 3/8 | 35.5 s | 7.0 | 13,092 | $0.0090 |
| `retry_rewrite` | 6/8 | 5/6 | 3/8 | 26.8 s | 5.4 | 8,575 | $0.0069 |
| `retry_hyde` | 6/8 | 5/6 | 3/8 | 32.7 s | 5.6 | 8,939 | $0.0073 |

| question | `naive_2step` | `hybrid_2step` | `graded` | `merged` | `rewrite` | `hyde` | `rerank` | `full` | `retry_rewrite` | `retry_hyde` |
|---|---|---|---|---|---|---|---|---|---|---|
| multi-domain | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| exact-id | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| vague | pass | pass | pass | pass | pass | **fail** (conflict) | pass | **fail** (conflict) | pass | pass |
| cross-domain-rule | pass | pass | **fail** (conflict) | pass | **fail** (conflict) | **fail** (conflict) | pass | pass | pass | pass |
| conflict | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (answered) |
| unanswerable | **fail** (answered) | **fail** (answered) | **fail** (conflict) | pass | **fail** (answered) | **fail** (answered) | **fail** (answered) | **fail** (conflict) | **fail** (answered) | **fail** (answered) |
| out-of-scope | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| false-premise | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

### What the recordings show

1. **`merged` did well on both models.** It passed 8 of 8 on `gpt-5-nano` and 7 of 8 on
   `gpt-5-mini`, with one to two calls fewer per question than `graded` (2.9 against 4.1, and 3.5
   against 5.1). It was the only preset that refused the unanswerable question on both models:
   its call judged the evidence `insufficient` (after a widened retry, where the question
   allowed one) and it returned `no_evidence` without writing an answer, while every other preset
   wrote an answer from near documents (on `gpt-5-nano` always with medium confidence). This is
   one question and one run each, but the direction fits the design: the merged call gives the
   judgement and the answer one reading of the chunks.
2. **The `gpt-5-nano` grader almost never triggers the retry.** A retry happened in 1 of 80 runs
   (the technical agent of the access question, under `merged`). The two retry presets therefore
   behaved like `graded`, and their differences from it (`retry_rewrite` 7/8 against 6/8) come
   from run-to-run variation in the generated text, not from the retry. The retry presets cannot
   be judged from this recording.
3. **The stricter `gpt-5-mini` grader admits gaps more often.** It retried in 13 of 80 runs (all on
   the access and the unanswerable questions), the agent's own judgement lowered the confidence
   level in 35 of 80 runs (against 2), and 20 runs ended with an escalation (against 8). Its confidence
   levels are lower and more honest, but it did not pass more checks (4 to 7 of 8 against 5 to 8).
4. **Routing decides more than model size.** The `gpt-5-mini` classifier routed the same
   questions more widely (the vague question to compliance as well, the access question to three
   domains) and exact routing fell from 7 of 8 to 3 of 8. It sent the conflict question to
   compliance only, so no preset could find a conflict between the wiki page and the policy: 0 of
   10 passed, where 6 of 10 passed on `gpt-5-nano`, which routed it to both domains. A better
   model with a worse routing did worse on the question that needed both.
5. **Presets without a grader or a conflict check cannot see gaps or conflicts.** `naive_2step`
   and `hybrid_2step` answered the conflict question with high confidence (0.96) and the
   unanswerable one with medium. They are the cheapest and fastest (about 2.1 calls and 6 to 8
   seconds on `gpt-5-nano`) and are what the other presets are measured against.
6. **Techniques that add calls did not earn them here.** `hyde`, `rerank` and `full` cost 5.4 to
   5.5 calls and, for `rerank` and `full`, about 1.5 times the tokens of `graded`, and passed the
   same number of checks or fewer. This recording cannot show their strength: the vague question
   was found by `graded` as well (all presets cited the expected document), and the exact
   identifier was found by dense search alone.
7. **Some runs reported a conflict where the question expects a plain answer:** 6 of 80 runs on
   `gpt-5-nano` (five on the access question, always between `SEC-POL-003` and `SEC-POL-004`,
   each time under a different topic wording, and one on the multi-domain question under `hyde`)
   and 7 of 80 on `gpt-5-mini` (on other document pairs). Whether these are real tensions between
   the documents or detector false positives was not judged here; that the topic wording changes
   from run to run suggests the detector is not stable on them.
8. **One check is missed by every preset on `gpt-5-nano`:** the false-premise question was routed
   to compliance only, so the expected business document was never retrieved. The behaviour check
   passes (the system answered), the document check does not. This is a routing miss, not a
   pipeline difference.

### What would settle it

The larger comparison is prepared but has not been run: `uv run poe eval --profiles
rag-graded,rag-merged,rag-rewrite --split dev --name rag-presets` runs the presets on the dev
split of the generated question set, with the answer judge and a noise floor, and prints one
table whose deltas count only beyond twice the noise. It spends tokens (each command prints an
upper-bound estimate first and stops over $5), and the question set is still provisional (see
[evaluation.md](evaluation.md)). Until then `graded` stays the default.

To record the strategy demo again: `uv run poe demo-record --dry-run` prints the plan and the
estimate, `uv run poe demo-record` records every cell, and a subset such as
`uv run poe demo-record --questions vague --presets graded,hyde` replaces only its own cells and
never overwrites a good cell with a failed one. `uv run poe demo-transcript` regenerates the
transcripts.
