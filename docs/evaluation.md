# Evaluation

How the system is measured: where the test questions come from, how an answer is scored, how
noise and regressions are handled, what a run costs, and how to run each command.

> **Status: provisional.** The generated question set (`r2`, 85 items) has not been reviewed by a
> person: every item is still `pending` in `eval/review/r2.yaml`. The model that grades answers
> has not been checked against hand labels (`eval/judge_check.yaml` is not filled in). So every
> number that comes from this set is a direction, not a verdict, and the reports say so in their
> first lines. Nothing here depends on those numbers being final: the harness, its separation
> rules and its tests are complete, and the review and the judge check are the open steps (see
> [Open steps](#open-steps)).

All commands below run offline unless they say they call a model. Models used for evaluation are
set in `.env` (`EVAL_*` variables, see `.env.example`); every command that calls a model supports
`--dry-run`, which prints the estimate and calls nothing.

## The dataset pipeline

The aim is a set of realistic questions with a trustworthy answer key, written without the
system under test having influenced them. Seven steps, each a command of `scripts/eval_data.py`
(`uv run poe eval-data <step>`):

| Step | What happens | Output |
|---|---|---|
| 1. `cards` | A model reads each of the 42 documents and writes a short paraphrased **card**: an abstract, the topics, what the document answers. A card that copies the document's wording is rewritten once and flagged if it still copies. | `eval/cards/*.json`, `eval/cards/REVIEW.md` |
| 2. `questions` | A **different** model writes questions from the cards only and never sees a document, in the voice of a named employee (the personas of `eval/generation.yaml`). The quota table says how many of each type to write, and which documents the multi-document, conflict and cross-domain questions are built from. | `eval/candidates/<run>.jsonl` |
| 3. `label` | A **judge** model reads the full text of the documents a question is about and decides the right answer: the behaviour (answer, no evidence, conflict, out of scope), the supporting sections, the key facts. Code maps the sections the judge names onto real chunk ids and rejects a section that does not exist. A disagreement with what the question writer intended goes to a person (`needs_review`), not to either model. | `eval/labelled/<run>.jsonl` |
| 4. `filter` | Code removes copies and near-duplicates (below). | the same file, with reasons |
| 5. `review` | A review sheet with one entry per surviving question. | `eval/review/<run>.yaml` |
| 6. a person | Sets `accept` or `reject` for each item and may correct a field under `edit` (an edit wins over what the models produced). Running `review` again keeps decisions unless the item itself changed. | the sheet |
| 7. `freeze` | Merges the accepted items, assigns ids, splits them into `dev` and `test`, writes the set with a manifest. A version is never overwritten. | `golden-v1` (not made yet) |

**The question types** are paraphrase, exact identifier, vague, multi-domain, conflict,
unanswerable, out of scope, procedural, cross-domain rule, numeric, negation and false premise.
Hand-written questions (`eval/handwritten.yaml`, and the three assignment questions) go through
the same labelling and review, so their answer keys are also checked against the documents; they
are measured but never rejected by a filter, because a person chose them.

**The filters** (`rag_system/evaluation/filters.py`): a question is rejected if it shares more
than 70% of its content words with the text it is answered from (a copy), has fewer than 4 or more
than 60 words, is mostly not English, or is a near-duplicate (cosine similarity above 0.92 to
another question). A balance report shows how many items each type and domain have.

**The split.** `freeze` puts about 30% of each type and behaviour stratum in `test` with a seeded
shuffle, so the split does not depend on input order. The three assignment questions are always in
`test`. Tuning is done on `dev`.

**The generated set `r2`.** 77 generated questions plus 14 hand-written ones (the three assignment
questions and examples from the probe files) were labelled; after the judge's one rejection and
the filters, the review sheet holds 85 items, of which 14 are flagged for a closer look (mostly where the judge
found no evidence for a question the writer expected to be answerable). Until a person has
accepted or rejected each one, the harness can already use it: the **provisional** dataset
(`provisional:r2`) is every item that no filter and no reviewer rejected, with its seeded
dev/test split: 73 items, 50 dev and 23 test. The other 12 are left out until a person decides,
because their labels contradict each other (the judge found no evidence for a question whose type
says it is answerable). It is marked provisional in every report and in the comparison
files.

### The separation rules

`rag_system/evaluation/separation.py` enforces which models may take which job, and a command
refuses to run when they clash:

- the question writer must not be the model that wrote the cards, nor the model the system runs
  on (it would echo wording it already produced, or answer best);
- the judge that labels must not be the question writer, nor the system's model;
- the labelling judge may be the card model only when asked for explicitly
  (`--allow-same-judge`), and the manifest records that. The `r2` run used this override: its
  cards and its labels both come from `gpt-5.4-mini`, and its questions from `gpt-4.1-mini`;
- the model that grades the system's answers (`EVAL_ANSWER_JUDGE_MODEL`, default `gpt-5.4` at
  `low`) must not be one of the models a profile runs on, nor the question writer.

A manifest next to each run records the models, the reasoning efforts, the prompt fingerprints and
the code version (a `+dirty` suffix when the working tree had uncommitted changes).

### Running the dataset steps

```bash
uv run poe eval-data cards --dry-run                 # calls and tokens; calls nothing
uv run poe eval-data cards                           # write the missing and stale cards
uv run poe eval-data cards --check                   # compare the cards with the stored documents
uv run poe eval-data questions --run-id r1 --dry-run
uv run poe eval-data questions --run-id r1           # write questions from the cards
uv run poe eval-data label --run-id r1               # the judge labels them
uv run poe eval-data filter --run-id r1              # copied wording, duplicates, length
uv run poe eval-data review --run-id r1              # write eval/review/r1.yaml
uv run poe eval-data review --run-id r1 --interactive
uv run poe eval-data freeze --run-id r1 --version v1 # after the review
```

Answers of the models are cached in `eval/cache/` (a hash of the model, the effort and the whole
prompt), so a repeated step costs nothing. The cache is not committed.

## What a run measures

`uv run poe eval` runs the real orchestrator on a split and scores each answer. The orchestrator
is stateless: no query log, no tickets and neutral weights, so a run leaves nothing in the
database and is not changed by earlier feedback. It has the routing guard on (the flag of the
preset decides), so a run measures the system as it answers, and the recorded routing of a
question is the classifier's alone.

| Group | Metric | How it is computed |
|---|---|---|
| Routing | exact domains, precision, recall | the domains asked against the expected domains (empty for out-of-scope) |
| Retrieval | hit@5, MRR, recall@5 | the supporting chunk (or document) among the first 5 results of the union of the domains' lists; MRR is `1 / rank` of the first one |
| Answer | share of key facts | the judge says, per fact, whether the answer states it (present, partial counting half, missing, contradicted) |
| Answer | faithfulness | the share of the answer's cited sentences that their cited chunks support; a sentence without a marker is unsupported by definition |
| Citations | validity, uncited sentences | markers that exist among those the answer wrote; sentences without a marker, per answer |
| Behaviour | as expected | answer: in scope and cited; no evidence: not answered at high or medium, and escalated; conflict: the answer gives the winning version; out of scope: refused |
| Leak | unanswerable answered at high or medium | the safety metric: a gap must never look confident |
| Conflicts | detected, right winner | reported separately from behaviour: a system that routes the question to the winning policy alone answers correctly without ever seeing the conflict |
| Cost | latency p50 and p95, calls, tokens, cost per question | from the run records and the dated price table `eval/prices.yaml` |

What a model cannot be trusted with stays in code: which sentences exist, that a sentence
without a marker is unsupported, and that a verdict covers every key fact exactly once. A judge
call that fails or returns an incomplete verdict is a judge error, and the item's answer metrics
are missing, never zero. A run that never reached a model (a provider outage) is reported as
broken, and is not valid data.

### Profiles

A profile (`eval/profiles.yaml`) is a named set of setting overrides: models, reasoning efforts,
the RAG preset and the confidence bounds. It never changes secrets, the database or time limits,
so a comparison differs in one thing. Every profile states all its model settings, so a run does
not depend on the developer's `.env`.

| Profile | What it is |
|---|---|
| `default` | the recommended setup: `gpt-5.4-nano`, with `gpt-5.4-mini` for routing and conflict detection |
| `a-current-old`, `b-nano`, `d-mini` | the other configurations of the model comparison |
| `demo-cheap`, `demo-mini` | every role on `gpt-5-nano` or `gpt-5-mini`; used by the strategy demo recordings |
| `rag-graded`, `rag-naive`, ... | `default` plus one RAG preset each, so a comparison differs in the pipeline only |

### Running a measurement

```bash
uv run poe eval --profiles default,b-nano --split dev --dry-run   # the estimate
uv run poe eval --profiles default,b-nano --split dev             # one comparison table
uv run poe eval --profile default --split dev --repeat 3          # the same questions three times
uv run poe eval --profiles rag-graded,rag-naive,rag-rerank --split dev --name rag-presets
uv run poe eval-compare RUN_DIR_OR_PROFILE ...                    # compare finished runs
```

The comparison table shows deltas against the first profile and marks one only when it exceeds
twice the measured noise. Put the reference profile first. Use `DB_POOL_MAX_SIZE=24` in the
environment at the default concurrency of 4. `--resume RUN_DIR` continues an interrupted run:
records are written as each question finishes.

## Noise floor and regression gate

A single run of a model is not a measurement: the same question gives different answers. So
before any claim, the noise is measured.

- **Noise floor.** `uv run poe eval-noise` runs the `default` profile three times on the dev split
  and stores the mean and standard deviation of every metric (`eval/noise/default.json`). On the
  provisional dev split (50 items) the standard deviation over three runs was 0.023 for key facts,
  0.027 for hit@5, 0.023 for MRR, 0.020 for exact routing and 0.026 for faithfulness. A change of
  0.05 in key facts is a real change; a change of one question is not.
- **Baseline.** `uv run poe baseline --profile default --force` runs the dev split and stores the
  result (`eval/baselines/default.json`). It refuses a dirty git tree without `--force`.
- **Regression gate.** `uv run poe regress --profile default` runs the dev split again and
  compares it with the baseline using the tolerances of `eval/regression.yaml`, each at least
  twice the measured standard deviation (for example key facts may drop by 0.05, a leak may not
  rise at all). Exit code 0 passes, 1 is a regression, 2 means the baseline is not comparable:
  runs of different data, judge or embeddings are refused, not judged. The CI workflow can run it
  on demand (it spends tokens, so it never runs on push).
- **When a prompt changes.** Prompts are snapshotted in `tests/snapshots/prompts/`; a changed
  prompt fails a unit test until the snapshot is updated, which should be followed by
  `uv run poe regress` and, if it passes or improves, a new baseline in the same commit.

The two conflict metrics are not gated: the dev split has only four conflict items, and a single
run's detection rate swings by a quarter.

## The answer judge and its check

The judge is a model outside every profile. One call per answer returns, for every key fact,
whether the answer states it, and for every cited sentence, whether the cited chunks support it.
It reads the text of the cited chunks as the run's trace recorded it, which can be shorter than
the stored chunk, so faithfulness is a rough number.

`uv run poe judge-check --init RUN_DIR` writes 20 answers from a finished run with the judge's
verdict beside an empty `human` field per fact in `eval/judge_check.yaml`. A person fills in what
they see (present, partial, missing, contradicted), then `uv run poe judge-check` reports how often
the judge agrees: it passes at 85% agreement on whether a fact is stated at least in part. A
baseline is trusted only when the check passed for the judge model and prompt that made it. The
file is prepared and not yet filled in, so the judge is **not validated**, and the reports say so.

## The cost guard

Every command that calls models prints an upper-bound estimate first (calls, tokens and dollars,
from the dated price table, with the judge's calls included) and stops when it is over $5 unless
`--yes` is given. The strategy recorder has its own limit of $1 (`uv run poe demo-record
--dry-run`). Reports state the cost per 1,000 questions and say when a model is missing from the
price table. A model call is a cached call when the prompt has been seen before, which is free.

## Results so far (provisional)

The first harness comparison, on the 50 dev items of the provisional set, one run per profile
(the noise was measured on `default` and applied to the other), with the answer judge `gpt-5.4`
at `low`: the same `eval/comparisons/2026-12-09.md` that the run wrote.

| | `default` (configuration C) | `a-current-old` (`gpt-5-nano`, `minimal`) |
|---|---|---|
| Routing, exact domains | 66% | 56% |
| Retrieval, hit@5 | 84% | 84% |
| Share of key facts | 0.62 | 0.57 |
| Sentences supported by their citations | 74% | 70% |
| Behaviour as expected | 94% | 86% |
| Unanswerable answered at high or medium | 50% | 75% |
| Median / p95 seconds | 8.5 / 15.1 | 10.0 / 14.9 |
| Cost per 1,000 questions | $3.63 | $1.19 |

Routing, key facts and behaviour differ beyond the noise; hit@5 and faithfulness do not. This
repeats the finding of the earlier model comparison on 32 hard questions (see
[decisions.md](decisions.md#a-model-and-a-reasoning-effort-per-role)). Two unanswerable questions
are still answered at medium confidence by `default` in every run; both have close documents, so
they may be label errors to fix in review rather than leaks. The profiles `b-nano` and `d-mini`
and the RAG preset profiles have not been measured on this set.

## Smaller checks that predate the harness

These hand-written probes are fast and still used:

| Command | What it measures |
|---|---|
| `uv run python scripts/eval_probes.py` | hit@5 of the hand-written retrieval probes per domain (`data/probes/`) |
| `uv run poe eval-routing` | the classifier on 34 labelled routing questions |
| `uv run poe calibrate` | answerable and unanswerable questions: the confidence thresholds and the conflict-detection report, written to `eval/calibration/` |
| `uv run poe calibrate-guard` | the routing guard's similarity bar: the best-chunk similarity of every domain for the labelled routing and demo questions, embedding calls only, written to `eval/calibration/routing-guard-<date>.json` |

## Open steps

1. Review `eval/review/r2.yaml` (accept, reject or edit each item; the flagged ones first), then
   `uv run poe eval-data freeze --run-id r2 --version v1`.
2. Re-measure the noise on the frozen set (`uv run poe eval-noise --dataset golden-v1`), derive new
   tolerances in `eval/regression.yaml` and store a new baseline.
3. Fill in `eval/judge_check.yaml` and run `uv run poe judge-check`.
4. Run the RAG preset profiles and the two profiles not yet measured (`b-nano`, `d-mini`).
