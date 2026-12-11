# Development

How to set the project up for development, the commands, the test layers, LangGraph Studio, the
strategy recorder and tracing. Running the system only needs Docker; see the "Quick start" of the
[README](../README.md).

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker, and an OpenAI API key. The project was
developed on macOS with Python 3.12.

```bash
uv sync                      # create .venv and install the locked dependencies
cp .env.example .env         # add OPENAI_API_KEY; the recommended model block is inside
uv run poe up                # Postgres with pgvector on host port 5433
uv run poe check             # smoke test: settings, Postgres, every model and reasoning effort
uv run poe seed              # embed data/ and load it (safe to repeat)
uv run poe dev               # the API with auto-reload on http://localhost:8000
```

`.env` is ignored by git; never commit it. `uv run poe check` prints the models your key can use
and tries each configured model with its reasoning effort, so a combination a model does not
accept fails there, with the list it does accept. Dependencies are in `pyproject.toml` and
`uv.lock`; `requirements.txt` is generated from the lock with `uv run poe reqs` and is never
edited by hand.

Use `uv run` for everything, not `pip`. The web page and the API documentation are served by the
API itself: <http://localhost:8000> and <http://localhost:8000/docs>.

## Commands

Every command is a task of `pyproject.toml` run as `uv run poe <task>`. Arguments follow the task
name directly (`uv run poe eval --profile default --split dev`); do not put `--` before them.

| Task | What it does | Calls a model |
|---|---|---|
| `check-all` | every offline gate in order: `lint`, `fmt-check`, `typecheck`, `imports`, `test`, `check-notebook` | no |
| `lint`, `fmt`, `fmt-check` | `ruff check`; format the code; check the format | no |
| `typecheck` | `mypy` in strict mode over `rag_system`, `scripts` and `tests` | no |
| `imports` | `import-linter`: the layer rules and the "nothing at runtime imports the evaluation package" rule | no |
| `test` | the offline tests with an 85% coverage floor | no |
| `test-int` | integration tests (needs Postgres from `poe up`) | no |
| `test-live` | tests with real models (needs `REAL_OPENAI_API_KEY`; spends tokens) | yes |
| `up`, `down`, `reset-db` | start or stop Postgres; `reset-db` **deletes** the database volume | no |
| `check` | the services smoke test | a few tiny calls |
| `seed` | embed and load `data/` | embeddings |
| `review` | the offline review of thumbs-down feedback: judges each unreviewed item against its logged trace and prints the findings and the proposed weight changes; `--since TIME` limits it, `--what-if` also answers the affected questions with the current and the proposed weights, `--apply --note "..."` writes the proposals (without `--apply` nothing is written) | yes, one call per feedback item (and the answering models for `--what-if`) |
| `dev` | the API with auto-reload | when asked |
| `studio` | LangGraph Studio server (see below) | when run |
| `eval-routing` | the classifier on the labelled routing questions | about 25 calls |
| `calibrate` | the labelled calibration questions: confidence thresholds and the conflict report | yes |
| `calibrate-guard` | the routing guard's similarity bar on the labelled routing and demo questions | no model calls: about 40 embedding calls |
| `eval-data` | the evaluation dataset steps (`cards`, `questions`, `label`, `filter`, `review`, `freeze`) | yes, except `filter` and `review` |
| `eval`, `eval-compare`, `eval-noise`, `baseline`, `regress`, `judge-check` | measure, compare, noise floor, baseline, regression gate, judge check; see [evaluation.md](evaluation.md) | yes, except `eval-compare` |
| `demo-record`, `demo-video-check` | record the strategy demo; find a steady question to film | yes (`--dry-run` calls nothing) |
| `demo-transcript` | write a recording as a Markdown document | no |
| `notebook`, `notebook-html` | execute the demo notebook in place (the same in a container: `docker compose --profile notebook run --rm --build notebook`); export `docs/demo.html` | `notebook` yes |
| `check-notebook` | check the committed notebook is clean evidence | no |
| `reqs` | regenerate `requirements.txt` from the lock | no |

Other scripts (run with `uv run python scripts/<name>.py`; each starts with a docstring that
shows its usage):

| Script | What it does |
|---|---|
| `ask.py "question" [--debug] [--json] [--preset NAME]` | ask the whole system from the command line |
| `kb.py add / list / show / retire / delete / prune-logs` | manage documents; delete old query logs |
| `search.py "query" [--modes keyword]` | compare dense, keyword and hybrid search side by side |
| `eval_probes.py` | hit@5 of the retrieval probes per domain |
| `build_index_variant.py --schema NAME --chunk-size N` | a copy of the corpus with another chunk size, in its own schema |

## Tests

| Layer | Folder | What it proves |
|---|---|---|
| Unit | `tests/unit` | pure logic with fakes: scoring, resolution, parsing, prompts (snapshotted), the references of the documentation |
| Flow | `tests/flow` | the real graphs on scripted models; a case is a few lines of data and asserts the node path |
| Contract | `tests/contract` | one suite every store implementation must pass; the OpenAPI snapshot |
| Integration | `tests/integration` | the real Postgres: transactions, locks, metrics SQL (needs `poe up`) |
| Live | `tests/live` | real models: a cited answer, and a hidden instruction in a document is not followed |
| Scenarios | `tests/test_scenarios.py` | the three assignment questions over the real corpus with scripted models |

Prompt and OpenAPI snapshots are in `tests/snapshots/`. When a prompt snapshot test fails, review
the diff, update the snapshot, run `uv run poe regress`, and update the baseline in the same
commit if it passes or improves. After an intended change run
`UPDATE_SNAPSHOTS=1 uv run pytest tests/unit/test_prompt_snapshots.py
tests/contract/test_openapi_snapshot.py` and review the diff. Evaluation runs use no query log, no
tickets and neutral weights, so they leave nothing in the database.

Offline tests use fake settings (`tests/conftest.py`), so they need no `.env`. The documentation
has tests too: every relative link in the README and in `docs/` must resolve, every `poe` task and
script they name must exist, and every test named in [scenarios.md](scenarios.md) must exist.

## LangGraph Studio

Studio shows a run node by node, including the agents running in parallel. It reads `.env`, not
the profiles of `eval/profiles.yaml`, so set the models there first.

```bash
uv run poe studio            # langgraph dev --no-browser, on port 2024
```

Open <https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024> in **Chrome** (Safari
blocks a secure page from calling `http://127.0.0.1`); a free LangSmith account may be asked for.
The graph picker shows four graphs (`langgraph.json`):

| Graph | Input |
|---|---|
| `orchestrator` | `{"query": "What's the process for deploying a new microservice and what compliance checks are needed?"}` |
| `technical_agent`, `business_agent`, `compliance_agent` | `{"sub_query": "How do I roll back a service?"}` |

To choose the RAG pipeline of a run, set the run's context to a preset name, for example
`{"preset": "hyde"}`; an empty context runs the default preset. The `orchestrator` graph applies
the preset to its agents. A domain agent started alone searches with the domain's own `k`,
because the classifier is what normally sets it. No checkpointer is attached: Studio provides its
own, and the system keeps no state between questions
([decisions.md](decisions.md#no-checkpointer)).

## The strategy recorder

The notebook's section "RAG strategies compared" shows a recording, so the notebook costs nothing
for it and its numbers do not move. To record again (needs the key and a seeded database):

```bash
uv run poe demo-record --dry-run                                  # the plan and the estimate, no calls
uv run poe demo-record                                            # 8 questions x 10 presets (all but merged_simple)
uv run poe demo-record --questions vague --presets graded,hyde    # re-run two cells, keep the rest
uv run poe demo-record --record eval/demo/strategies-mini.json --profile demo-mini
uv run poe demo-video-check --repeat 3                            # which question is steady enough to film
uv run poe demo-transcript                                        # docs/demo-run.md from the recording
uv run poe demo-transcript --record eval/demo/strategies-mini.json   # docs/demo-run-mini.md
```

The recorder uses the `demo-cheap` profile of `eval/profiles.yaml` (`--profile` picks another),
runs the questions of `eval/demo/questions.yaml` through the stateless orchestrator and shares one
routing per question across presets. A plan whose estimate is over $1.00 stops unless `--yes` is
given. A partial run replaces only its own cells (each keeps its own timestamp) and never
overwrites a good cell with a failed one. `DEMO_STRATEGIES=quick` (three presets) or `live` (all
ten) makes the notebook compute the section itself instead of reading the file; nothing is
written to the database. The results are described in [rag-strategies.md](rag-strategies.md).

## Tracing with LangSmith

Tracing is optional. Set these in `.env` or in the shell (a variable already in the shell wins
over the file); the API, the scripts, the notebook and Studio all read them:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=multi-agent-rag
```

One request id ties together the log lines, the `X-Query-ID` header, the response body and the
run metadata of the trace, so a trace is found from a response.

Logs are text by default. `LOG_FORMAT=json` writes one JSON object per line (with `query_id`
and, for the access line of each request, `method`, `path`, `status` and `duration_ms`), the
format a log platform indexes; `LOG_LEVEL` sets the level. Keys and passwords are masked in both
formats.

## Running with Docker

`docker compose --profile app up --build` starts Postgres, seeds the documents and starts the API
(the README's quick start). `docker compose up -d` (or `uv run poe up`) starts Postgres only, for
development on the host. The compose file reads the key and the model settings from shell
variables or a `.env` next to it; the defaults are the smallest, fastest setup. Inside the compose
network Postgres is `postgres:5432`; on the host it is `localhost:5433`.

`docker compose --profile notebook run --rm --build notebook` runs the demo notebook in a container.
The `notebook` stage of the `Dockerfile` holds the locked dependencies with the development group
(Jupyter) and no code: the repository is mounted at `/app`, so the notebook reads `data/`, `eval/`,
`docs/scenarios.md` and the test fixtures from the checkout and writes its executed copy back into
`notebooks/`. It runs as root so that it can write into the mount whatever the host user's id is,
and it has git for the scenario that checks that no secret is tracked. The runtime image (the API
and the seed) stays the last stage, the default build target, and runs as a non-root user.
