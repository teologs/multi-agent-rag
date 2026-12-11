# The Self-Service Paradox: One Workflow Platform for Business and Power Users

**How to read this document.** Sections 0, 1, 2 and 4 are the overview: architecture, user experience and how the platform evolves. Section 3 is the **technical deep dive**. Start with 3.1.1 (the workflow format) and 3.3 (extension mechanisms); the rest of section 3 (execution, scripts, gateway, identity, data models) is for readers who want the implementation details.

## Contents

0. [Summary](#0-summary)
1. [Architecture design](#1-architecture-design)
   1. [Overall system architecture](#11-overall-system-architecture)
   2. [Interface connections](#12-interface-connections)
   3. [Progressive disclosure strategy](#13-progressive-disclosure-strategy)
2. [User experience strategy](#2-user-experience-strategy)
   1. [Transitions between capabilities](#21-transitions-between-capabilities)
   2. [Interface design](#22-interface-design)
   3. [Onboarding pathways](#23-onboarding-pathways)
3. [Technical implementation](#3-technical-implementation) *(deep dive)*
   1. [Key components](#31-key-components)
   2. [Data models](#32-data-models)
   3. [Extension mechanisms](#33-extension-mechanisms)
4. [Long-term maintainability](#4-long-term-maintainability)
   1. [Platform evolution](#41-platform-evolution)
   2. [Adding capabilities](#42-adding-capabilities)
   3. [Community and governance](#43-community-and-governance)

---

## 0. Summary

Employees build workflows that call the company's internal microservices. Two groups want opposite things:

| | Business users | Power users |
|---|---|---|
| Want | Templates, wizards, drag and drop | Code, direct API access, custom logic |
| Fear | Blank pages, syntax, breaking things | Being boxed in by a UI |
| Typical workflow | "When an order is refunded, email the account manager" | "Every night, pull orders, score them with our own logic, update three systems" |

**The approach: one platform, one workflow format, several ways to build it.**

- **API first.** Every feature is a public API. The visual builder is one client of that API, with no private endpoints. Power users and other systems can call the same REST API directly.
- **One artifact.** A workflow is one document, stored as JSON and readable as YAML. The visual builder, the API and the AI assistant all produce the same document, so a business user and a power user can work on the same workflow. People build in the visual builder or write code in script steps; YAML is for reading, export and import, not for hand editing.
- **Custom logic is a step, not a separate product.** When the built-in steps aren't enough, a power user adds a **script step**: a Python function with typed input and output, run in a sandbox. Published scripts appear in the catalog as normal steps that business users can drag in.
- **Core rule: workflows orchestrate, scripts compute.** Order, branching, loops and retries belong to the engine. Scripts are short, stateless calculations. This keeps the engine simple and every workflow visible in the builder.

**Scope and assumptions:**

- Internal employees only. One company, no multi-tenancy.
- 10,000 employees, about 2,000 who build workflows, 10,000 active workflows.
- Expected load 100,000 runs/day. **Design target 1,000,000 runs/day**, about 10 steps per run, peaks at 10× the average (≈1,200 step executions/s at peak).
- Most steps are microservice calls (≈0.3 s); about 20% are scripts (≈0.5 s).

---

## 1. Architecture design

### 1.1 Overall system architecture

The diagram shows the target architecture. Components marked **P2** or **P3** arrive in later phases (section 4.1); everything else is in the first release.

```
   Employees: browser · SDK                               External systems
              │                                         (send webhooks, P2)
     ┌────────▼────────┐                                      │
     │ Internal LB     │  corporate network          ┌────────▼────────┐
     └────────┬────────┘                             │ Public LB  (P2) │  /hooks only
              │                                      └────────┬────────┘
     ┌────────▼───────────────────────────────────────────────▼────────┐
     │ API gateway: TLS · login check · rate limits · routing          │
     └───┬───────────────────┬─────────────────────────────┬───────────┘
         │                   │                             │
   ┌─────▼──────┐   ┌────────▼───────────┐        ┌────────▼────────┐
   │ Auth       │   │ Platform API       │        │ Webhook ingress │
   │ service    │   │ workflows, catalog,│        │ verify, start   │
   │ (SSO)      │   │ runs, access,      │        │ run  (P2)       │
   └────────────┘   │ AI assistant (P2)  │        └────────┬────────┘
                    └───┬────────────┬───┘                 │
                        │            │ start runs          │ start runs
   ┌────────────────────▼──────┐   ┌─▼─────────────────────▼───────────┐
   │ PostgreSQL: users, teams, │   │ Temporal: run state, retries,     │
   │ access, workflows and     │   │ timers, schedules (cron, polling) │
   │ versions, history outbox  │   └──────┬─────────────────────┬──────┘
   └────────▲─────────┬────────┘   ┌──────▼──────────┐   ┌──────▼─────────┐
            │         │            │ Workflow workers│   │ Script runners │
            │ run     │ outbox     │ walk the steps  │   │ sandboxed      │
            │ ended   │            └──────┬──────────┘   └──────┬─────────┘
            └─────────┼───────────────────┤                     │
                      │                   └──────────┬──────────┘
             ┌────────▼───────┐            ┌─────────▼─────────┐
             │ Outbox relay   │            │ Connector gateway │──► microservices (REST, gRPC),
             └────────┬───────┘            └───────────────────┘    external SaaS (P3)
             ┌────────▼───────┐
             │ Event bus      │──┬──► History writer ──► MongoDB (finished runs)
             └────────────────┘  └──► Notifier (P2) ──► email, chat

   Shared: Redis (sessions, rate-limit counters, caches) · Object storage (large payloads,
           logs, script bundles) · Secret manager (credentials) · Metrics, logs, traces
```

**Components:**

| Component | Job | Scales on | Phase |
|---|---|---|---|
| Internal load balancer | UI, API and SDK traffic from the corporate network | Managed | 1 |
| API gateway | TLS, checks the login (cookie or token), rate limits, routing | Requests/s | 1 |
| Auth service | SSO login, sessions, personal access tokens, user sync from the identity provider | Low load | 1 |
| Platform API | Workflows (drafts, validation, publish), catalog, runs, access management. One service. | Requests/s | 1 |
| Temporal | Durable execution: keeps every run's state, retries steps, survives crashes; later timers and schedules. Self-hosted or Temporal Cloud. | Managed / cluster | 1 |
| Workflow workers | Run the generic "run a published workflow" logic: walk the definition and execute each step | Task queue depth | 1 |
| Script runners | Run script steps, each in its own throw-away sandbox | Task queue depth | 1 |
| Connector gateway | The only way out: every call to a microservice goes through it | Requests/s | 1 |
| Outbox relay, event bus | Move finished-run records out of Postgres to whoever needs them | Relay lag | 1 |
| History writer | Writes finished runs to MongoDB in batches | Consumer lag | 1 |
| Notifier | Sends the notifications users subscribed to (failed, succeeded, still failing, ...) | Consumer lag | 2 |
| PostgreSQL | Source of truth for users, access and workflow definitions; the history outbox | Primary + standby + read replica | 1 |
| MongoDB | Run history: every step's input, output, status and timing | Replica set, sharded later | 1 |
| Redis | Sessions, shared rate-limit counters, permission cache. Losing it loses no runs. | Managed | 1 |
| Public load balancer, webhook ingress | Webhooks from other systems. Employees never use this entry, and the API is never exposed to the internet. | Requests/s | 2 |
| AI assistant | Builds and explains workflows (module of the Platform API) | Requests/s | 2 |
| External SaaS connectors | MS Teams, Jira, Salesforce, ... through the same gateway | — | 3 |

**Stateless services.** No service keeps a user's or a run's state in its own memory. Everything lives in Postgres, Temporal, Redis or object storage, so any instance can serve any request and every service scales by adding instances.

**How the platform talks to the microservices.** All calls go through the connector gateway, which speaks whatever the service exposes (REST by default, gRPC where a service only offers that, later events). Workflows and scripts never see the protocol: they call an action such as `orders.list_orders@v1` with JSON and get JSON back. The service's own logs show which user and run each call was for.

### 1.2 Interface connections

**Every interface produces the same document through the same API:**

```
   Templates / wizard ──┐
   Visual builder ──────┤                               ┌─► engine runs it
   YAML import ─────────┼──► Platform API ──► workflow ─┤
   AI assistant (P2) ───┤    (validate,       (JSON,    └─► history, events
   REST API ────────────┘     publish)        YAML view)
```

- There is no "business workflow" and "developer workflow"; there is one workflow, shown in different ways.
- The visual builder can show any valid workflow. Script steps and advanced settings appear as boxes with a form, so nothing a power user writes breaks the business user's view.
- JSON is what the platform stores and the API speaks. YAML is the same structure in a readable form: a read-only view in the builder, and the format for export, import and git. Nobody has to edit YAML by hand.

**How the runtime parts connect:**

```
  Platform API ──start run──► Temporal ◄──► Workflow workers ──call──► Connector gateway ──► microservices
       ▲                                 ◄──► Script runners (SDK calls also go through the gateway)
       │ run history                            │ run ended
       │                                        ▼
    MongoDB ◄── history writer ◄── event bus ◄── outbox relay ◄── history_outbox (Postgres)
```

1. **Publish:** the Platform API validates the workflow and stores it as an immutable version.
2. **Start:** a manual or API call (later a trigger) starts a Temporal workflow for that version.
3. **Execute:** workflow workers walk the steps. Each step calls a service through the connector gateway, or a script runner for script steps. Temporal records each step's result, so a crash never loses progress.
4. **Record:** when the run ends, one record with all its steps is written to the history outbox. The relay publishes it to the event bus; the history writer stores it in MongoDB and, from phase 2, the notifier sends notifications.
5. **Inspect:** finished runs come from MongoDB; a run still in progress is shown from Temporal.

### 1.3 Progressive disclosure strategy

Each level is the one below plus a little more:

| Level | Who | What they see | What stays hidden |
|---|---|---|---|
| 0. Use a template | Anyone | A wizard: pick a template, answer 3–5 questions, turn it on | The workflow itself |
| 1. Visual builder, Simple mode | Business users | Steps from the catalog placed in order, a field picker for data from earlier steps, "only continue if…" built from dropdowns | Branches, loops, variables, templates |
| 2. Visual builder, Advanced mode | Experienced builders | Drag-and-drop **if/else**, **loop** and **set variable** blocks (a variable can take different values under different conditions, e.g. priority = "high" when amount > 1000), retry and timeout settings, error handling, a read-only YAML view | Templates typed by hand, code |
| 3. Templates | Power users | Jinja typed by hand in fields: references, comparisons, filters, and `{% if %}` / `{% for %}` to format text such as email bodies | Code |
| 4. Script steps | Power users | Python with typed input and output, inline or published to the catalog; the SDK to call services | — |
| 5. Direct API | Developers | The public REST API: start runs from other systems, import and export workflows | — |

What decides what is shown:

- **The workflow, not the person.** A workflow that uses branches or templates opens with those parts visible; a simple one opens simple.
- **The user's choice.** Advanced mode is a switch, remembered per user.
- **The moment.** Retry settings appear when a step fails in a test run; the "add script" option appears in the step picker when no catalog step matches the search.

---

## 2. User experience strategy

### 2.1 Transitions between capabilities

Moving between levels is always a toggle, never a migration or a rewrite:

| From | To | How |
|---|---|---|
| Template | Own workflow | "Use template" copies it into the team. It's a normal workflow that opens in the builder. |
| Simple mode | Advanced mode | A switch in the same editor. Nothing is converted. |
| Visual builder | YAML | A read-only YAML view of the same document, and export as a file. |
| YAML file / API | Visual builder | Import the YAML in the UI or through the API; it opens on the canvas. |
| Inline script | Shared step | "Publish to catalog" turns it into a versioned step anyone can drag in. |
| Business user stuck | Power user help | Share the workflow with a power user, who adds a script step; the business user keeps owning and editing the rest. |
| Natural language (P2) | Workflow | The assistant writes a draft that opens in the builder. |

**Round-trip guarantee:** exporting YAML and importing it back gives the same workflow, and the builder can show anything the YAML can express. This is tested on every release, because the whole "one platform" promise depends on it.

### 2.2 Interface design

**Principles:**

1. **Start from something that works.** The first screen is the template gallery, not an empty canvas.
2. **Never a dead end.** When the simple tools can't do something, there's a next step: Advanced mode, a published script from the catalog, or asking the assistant or a power user.
3. **Safe to try.** Test runs with sample data, drafts separate from what's live, every published version kept, one-click rollback.
4. **Errors in plain language, at the step where they happened.** "The orders service didn't answer within 30 s (attempt 3 of 3)", not a stack trace.
5. **Same data for everyone.** Run history shows each step's input and output to business users and developers alike.

**Business users:**

- **Template gallery** with search by goal ("email someone when...").
- **Wizard** for templates: a few questions, then a preview of the steps it will create.
- **Visual builder:** drag steps from the catalog. Each step is a form generated from its input schema.
- **Using results of earlier steps, by drag and drop or by typing:**
  - A data panel lists the output fields of every earlier step, e.g. `fetch › items`, `fetch › count`.
  - A field can be dragged into any input, or into the condition of an if/else block. It shows as a chip and is stored as `{{ fetch.count }}`.
  - Users who prefer typing write `{{ fe` and autocomplete offers `fetch.count`.
  - Conditions are built from three parts: a field chip, an operator from a dropdown ("is greater than", "contains", "is empty") and a value or another chip. No syntax to learn.
- **Test run** on sample data before publishing, with each step's result shown on the canvas.
- **Run history:** a timeline per run; click a step to see what went in and what came out.

**Power users:**

- **Advanced mode** in the same builder, with autocomplete and validation as you type.
- **Script steps** written in the browser or locally.
- **The SDK** (section 3.1.3): a Python library for calling services, the same in script steps and on a laptop for testing.
- **The REST API:** start runs from other systems, and import or export workflows, with a personal access token.
- **Publish to the catalog:** turn a script into a reusable, versioned step for everyone.

**Everyone:** a failed-runs view per team from day one; notifications that users manage themselves from phase 2 (section 3.1.7).

### 2.3 Onboarding pathways

Onboarding has two parts: good documentation and an AI assistant that can build and explain.

**Three pathways:**

| Pathway | First hour | First week |
|---|---|---|
| Business user | Pick a template, run it on sample data in the playground, turn it on | Build a workflow from scratch in Simple mode; read the cookbook |
| Power user | Export a workflow as YAML, add a script step, try the SDK locally with a personal access token | Publish a script to the catalog; start a workflow from another system through the API |
| Service team | Read "Register your service as a connector" | Generate the manifest from their OpenAPI spec, set limits, publish their actions |

**Documentation:** one site, organised by who is reading.

- **Business users:** "Your first workflow in 10 minutes", short videos, a cookbook of common recipes.
- **Power users:** template (Jinja) reference, script step guide, SDK reference, REST API reference.
- **Service teams:** connector guide.
- **Reference pages are generated** from the catalog and the OpenAPI spec, so they can't fall out of date. Every step in the builder links to its page.
- **Playground:** new users start in a personal playground team with sample connectors, so they can experiment without touching real systems.

**AI assistant (P2)**, built into the builder:

- **Build:** "When an order over 10,000 is refunded, email the account manager." The assistant searches the catalog, writes a draft and opens it in the builder for the user to check.
- **Explain:** "What does this workflow do?", "What does this step need?", "Why did run 8123 fail?" It reads the workflow, the step documentation and the run history.
- **Teach:** it explains its choices in plain language, so users learn what "for each" and conditions mean along the way.

Guardrails:

- It only creates **drafts**. A person reviews and publishes.
- It works **with the user's permissions**: it only suggests services the user can access and reads only runs the user can see.
- Everything it produces goes through the **same validation** as a hand-built workflow.
- It answers from the docs and the catalog (retrieval) and cites the pages it used.

It's a module of the Platform API that calls an LLM with a small set of tools: `search_catalog`, `get_step_schema`, `validate_draft`, `test_run`, `get_run_history`.

---

## 3. Technical implementation

> **Deep dive.** This section shows how the design is built. For the overview, 3.1.1 and 3.3 are enough.

### 3.1 Key components

#### 3.1.1 Workflow definition

```yaml
schemaVersion: 1
name: Flag big orders
description: Find large orders from the last day and notify finance.
trigger:
  type: manual                                  # cron, webhook, polling come in phase 2
input:
  since_hours: { type: integer, default: 24 }
steps:
  - id: fetch
    uses: orders.list_orders@v1                 # microservice action
    input: { since_hours: "{{ trigger.since_hours }}" }

  - id: flag
    uses: script:finance/flag_big_orders@1.2.0  # published script, used like any step
    input: { orders: "{{ fetch.items }}", threshold: 5000 }

  - id: notify
    if: "{{ flag.count > 0 }}"
    uses: mail.send@v1
    input:
      to: finance-alerts@example.com
      subject: "{{ flag.count }} big orders"
      body: |                                   # Jinja formats the text
        {% for id in flag.ids %}
        - order {{ id }}
        {% endfor %}
```

- **Step types:** `uses` (a microservice action or a published script), `if`, `for_each`, `set` (store a value), `script` (inline code).
- **Templates: Jinja**, familiar from many automation tools. They read earlier results by **step id**: `{{ fetch.items }}` is the `items` field of step `fetch`'s output. Reserved names: `trigger` (the run's input), `loop` (the current item inside a loop) and `run` (run ID, start time). Variables from set-variable blocks are read by name, like steps; publish rejects a variable and a step with the same name. Step ids are short and renameable (e.g. `fetch`); renaming updates every reference.
  - **In value fields** a template references or compares data: `{{ fetch.items }}`, `{{ flag.count > 0 }}`. A field holding only one `{{ }}` keeps the value's type (a list stays a list, a number a number); a field mixing text and `{{ }}` becomes text.
  - **In text fields** (email body, message) `{% if %}` and `{% for %}` format the text.
  - **Which steps run** is decided by `if` and `for_each` blocks, never inside a template, so every branch is visible on the canvas. Values that depend on a condition use a **set variable** block with conditions, which the builder shows visually.
  - **Safety:** templates run in Jinja's sandboxed mode with time and output-size limits. At publish, every template is parsed and the names it references are checked to exist; at run time the engine renders a step's templates right before the step runs. Cost: type errors appear at run time, not at publish.
- **Versions:** publishing creates an immutable version. A run always finishes on the version it started with.

#### 3.1.2 Execution engine: Temporal

Runs are executed by **Temporal**, an open-source durable-execution engine (self-hosted, or Temporal Cloud as a service). We don't build our own.

- **One generic workflow,** "run a published workflow", reads the immutable definition and walks it. Each `uses` step and each script becomes a Temporal **activity**; `if`, `for_each` and `set` are evaluated in the workflow itself.
- **Temporal keeps each run's state:** which steps finished and what they returned. If a worker crashes, another one continues where it stopped, and finished steps aren't repeated.
- **Retries and timeouts** of each step are Temporal activity settings, taken from the step's configuration.
- **Idempotency keys:** a step can still run twice if a worker dies right after a call, so every call carries `Idempotency-Key: run_id/step/iteration`.
- **No duplicate runs:** the Temporal workflow ID is built from the start request (e.g. the API's idempotency key, later a webhook delivery ID), so a retried request can't start a second run.
- **Fairness:** per-team limits on steps and scripts in flight.
- **Later, without new machinery:** schedules for cron and polling (phase 2), and timers and signals if a wait step is ever needed.

Trade-off: Temporal is one more system to run (or pay for), in exchange for not building crash recovery, retries and timers ourselves.

#### 3.1.3 Script runtime

```python
from pydantic import BaseModel
from platform_sdk import services

class Input(BaseModel):
    orders: list[dict]
    threshold: float = 10_000

class Output(BaseModel):
    count: int
    ids: list[str]

def main(inp: Input) -> Output:
    big = [o for o in inp.orders if o["total"] > inp.threshold]
    return Output(count=len(big), ids=[o["id"] for o in big])
```

- Input and output schemas come from the type hints; the builder generates the step's form from them.
- **Sandbox:** one throw-away gVisor container per execution, taken from a pool of pre-started ones. No network except the connector gateway, no secrets, limits on time (15 min max) and memory. A separate worker pool, so a runaway script can't stall other workflows.
- Scripts call services through the SDK. Those calls go through the connector gateway and are checked against the workflow owner's access.

**The SDK.** One Python library, `platform_sdk`, for calling microservice actions as functions instead of hand-written HTTP requests. It calls the connector gateway's REST endpoint (`POST /api/v1/actions/{action}`) underneath.

```python
from platform_sdk import services
orders = services.orders.list_orders(since_hours=24)
```

| Where it runs | Authentication | Acts as |
|---|---|---|
| Inside a script step | Automatic: the run token is picked up from the sandbox | The workflow's owner; calls are part of the run (history, idempotency key per step, audit with the run ID) |
| On an employee's laptop, for testing | The user sets a personal access token | The user, with their own service access |

- The same code works in both places: a power user tests a script locally against real services, then pastes it into a script step.
- The gateway's action endpoint is reachable from the corporate network only, never the internet. Only actions in connector manifests can be called, with the same access checks, rate limits and audit; calls from outside a run get a smaller share of each service's limit.
- Services may offer a staging address, which the SDK uses for testing on a laptop.
- Scripts are stateless. Anything that must survive goes to a service or to the step's output.

#### 3.1.4 Connector gateway

Every outbound call (workflow steps, script SDK calls, later polling) goes through one service. On each call it:

1. checks the caller (a workflow worker, a script, or the SDK);
2. checks the workflow owner's access with `authorize()`;
3. applies the service's rate limit, concurrency limit and circuit breaker;
4. converts the call to the service's protocol (REST or gRPC, section 1.1) and adds credentials;
5. writes an audit entry.

Because it's the only way out, these rules can't be bypassed, and the platform can never flood a service.

**Actions are the contract; endpoints are an implementation detail.** Workflows never reference a URL or an RPC. They reference an **action**, such as `orders.list_orders@v1`. The connector manifest maps each action to a real endpoint:

```
  Workflow step                Action (the contract)              Manifest mapping              Microservice
  uses: orders.list_orders@v1  name, version, input and output    GET /v2/orders?since=...      orders service
                               schema, read/write level,          (REST, or an RPC for gRPC)
                               idempotent, limits
  ◄──── builders depend on this ────►  ◄──── the service team owns and may change this ────►
```

This is where the decoupling happens:

- **Behind the action, the service can change freely.** It can move an endpoint, release `/v2` of its API or switch from REST to gRPC. The service team updates the mapping, and workflows don't change.
- **A breaking change to the action itself** (input or output schema) becomes a new action version, `list_orders@v2`. Workflows pinned to `@v1` keep working. The usage index shows who still uses `@v1`, and `@v1` is removed only when nobody does.
- **Control is per action,** not per service:
  - its own version, deprecation and disable switch;
  - a `read` or `write` level that access checks use;
  - an `idempotent` flag that sets retry behaviour;
  - optionally its own rate limit (e.g. a heavy export endpoint gets a lower limit than a lookup).
- **A service exposes only the actions it chooses.** Internal or dangerous endpoints are simply not in the manifest.

**Keeping manifests in sync:**
- The manifest is generated from the service's OpenAPI or `.proto` file in the service's own CI.
- A contract test calls each action against the service's staging environment.
- A mismatch fails the service's build, not users' workflows.

#### 3.1.5 Access, offboarding and authentication

**Roles.** Every user belongs to one or more teams, with a role in each:

| Role | Can |
|---|---|
| Viewer | See the team's workflows and run history, start runs |
| Builder | Also create, edit, test and publish workflows; publish scripts and templates |
| Team admin | Also manage members and roles, transfer workflow ownership, grant access to the services their team owns |
| Platform admin | Manage connectors, catalog verification and platform settings (the platform team only) |

**Service access.** On top of roles, access to each service is `read` or `write` (write includes read):
- granted to a whole team, or to one user when only one person needs it (e.g. a team lead with payroll access);
- granted by the admins of the team that owns the service;
- a user's effective level is the highest of their own grants and their teams' grants.

**Workflows run as their owner** (the user who last published them).
- Publishing checks that the owner has the needed level on every service the workflow uses.
- Every call is checked again at run time, so revoked access takes effect even in the middle of a run.
- This prevents escalation: a builder without payroll `write` access can't publish a workflow that writes to payroll.

All checks go through one function, `authorize(principal, action, resource)`. Later rules (grants that expire, access requests with approval, a policy engine) change only that function.

**When someone leaves the company:**

1. The identity provider deactivates the user and notifies the platform automatically (SCIM).
2. Within seconds the platform:
   - marks the user inactive;
   - ends their sessions;
   - revokes their personal access tokens and external SaaS connections.
3. Workflows they own stop passing access checks, and their team admins are notified.
4. A team admin transfers each workflow to another member. Publishing under the new owner re-checks that the new owner has the access the workflow needs.
5. Their runs, history and audit entries stay, attributed to them.

**Authentication:**
- **Employees** log in with the company's single sign-on; the platform stores no passwords.
- **The SDK and other systems** use personal access tokens: scoped, expiring and revocable.
- **Outbound:** microservices accept calls only from the platform's own identity; external SaaS (phase 3) uses OAuth 2.0.

#### 3.1.6 Run history and notifications: the outbox pattern

History and notifications are about **finished runs**, not steps in progress. When a run ends, successfully or not, its last activity writes one record to a `history_outbox` table in Postgres: status, timing, and each step's input, output and error. A relay publishes new rows to the **event bus** (Kafka or the cloud provider's pub/sub), and every subscriber gets a copy.

```
  Run ends ──► history_outbox (Postgres) ──► outbox relay ──► event bus ──┬──► history writer ──► MongoDB
                                                                          ├──► notifier (P2) ──► email, chat
                                                                          └──► later: analytics
```

- If Kafka or MongoDB is down, runs still finish normally; their records wait in the outbox.
- Records are keyed by run ID, so a resent event is harmless.
- New consumers (notifications, analytics) subscribe to the bus without changing how runs execute.

#### 3.1.7 Failures, dead letters and notifications

| What fails | What happens | Where it ends up |
|---|---|---|
| A step | Retries with backoff, then the step's `on_error` rule: fail the run, continue, or go to another step | — |
| A run | Status `FAILED`, recorded with the other finished runs | The **failed runs view**: see the failing step's input and error, **re-run from the failed step** (within 30 days) or re-run all. This is the user-facing dead-letter queue: runs are never lost, only parked. |
| An event consumer | Retries, then moves the event to that consumer's **dead-letter topic** | Alert to the platform team; replayed after the fix |

**Notifications (phase 2),** arriving together with the triggers that start runs with nobody watching.

Notifications are **managed subscriptions**, not part of the workflow definition. Changing who gets told shouldn't require publishing a new version.

| Part | Options |
|---|---|
| **Subscriber** | A user, or a team (its members or its channel) |
| **Scope** | One workflow, all of a team's workflows, or a catalog item ("tell me when a script I use is deprecated") |
| **Events** | Run failed, run succeeded, still failing, recovered, trigger disabled, run slower than usual |
| **Channel** | In-app, email, chat (MS Teams in phase 3) |
| **Frequency** | Immediately, or a daily or weekly digest |

- **Defaults:** when a workflow is published, its owner is subscribed to "run failed" and "trigger disabled". Users and team admins change this in a notifications page, or through the API.
- **No spam:** for a workflow failing every minute, one alert, then an hourly "still failing (42 times)" summary, then a recovery message.
- **Custom handling:** a subscription can also start another workflow with the event's details (open a ticket, page someone).

#### 3.1.8 Scaling and resilience (summary)

- **PostgreSQL:** one cluster of three nodes: a primary, a synchronous standby in another zone (failover loses nothing) and a read replica, plus a connection pooler. It stays small (about 10 GB): run state lives in Temporal and history in MongoDB.
- **Everything else is stateless** and scales by adding instances: API on requests per second, workflow workers and script runners on task queue depth.
- **Rate limits in layers:** per user at the API gateway, per team in the workers, per service at the connector gateway (and per trigger at webhook ingress, in phase 2). Counters live in Redis so limits hold across all instances.
- **Redis** holds sessions, those counters and a permission cache. Losing it logs users out but loses no runs.
- **Observability:** one trace per run with one span per step, passed on to microservices; queue age as the main health signal.

### 3.2 Data models

**PostgreSQL: control data** (small, relational, needs transactions):

```
 users ─────────< team_members >───────── teams
   │               (role)                   │
   │                                        │
   └───< service_access >─── services ──────┘ owner team
          (user or team,       │
           read | write)       └───< actions (from connector manifests)

 teams ───< workflows ───< workflow_versions ───< workflow_version_uses
               │  (owner,      (immutable JSON)       (one row per action or
               │   published                           script a version uses)
               │   version)
               ├──── workflow_drafts (one per workflow, optimistic locking)
               └───< triggers (P2: type, config, polling cursor)

 catalog_items (scripts and templates: owner team, visibility, version, verified)
 connections   (P3: app or user, service, secret reference)  ·  audit_log
 notification_subscriptions (P2: user or team, scope, events, channel, frequency)
```

`workflow_versions` holds each published version and its definition. `workflow_version_uses` is an index next to it: one row for every action or script a version uses. It answers "which workflows use `orders.list_orders@v1`?" or "who still uses script 1.1.0?" with a simple query instead of searching inside every definition's JSON. Publish uses it to check the owner's access; deprecation uses it to find whom to tell.

```sql
workflow_versions (id, workflow_id, version_no, schema_version,
                   definition jsonb,          -- canonical JSON; YAML is generated on export
                   published_by, published_at)
workflow_version_uses                         -- lookup index, filled at publish
                  (version_id, uses,          -- e.g. 'orders.list_orders@v1'
                   level)                     -- 'read' | 'write'
service_access    (principal_type,            -- 'user' | 'team'
                   principal_id, service_id,
                   level,                     -- 'read' | 'write'
                   granted_by, granted_at)
notification_subscriptions                    -- phase 2
                  (id, subscriber_type,       -- 'user' | 'team'
                   subscriber_id,
                   scope_type, scope_id,      -- 'workflow' | 'team' | 'catalog_item'
                   events text[],             -- run.failed, run.succeeded, trigger.disabled, ...
                   channel,                   -- 'in_app' | 'email' | 'chat'
                   frequency)                 -- 'immediate' | 'daily' | 'weekly'
```

**PostgreSQL: history outbox.** Live run state lives in Temporal, so Postgres only holds finished runs on their way to MongoDB:

```sql
history_outbox (run_id PRIMARY KEY,           -- written once when the run ends
                record jsonb,                 -- status, timing, each step's input, output, error;
                                              -- payloads over 16 KB as object storage references
                created_at, published bool)   -- set by the relay; rows deleted after a day
```

**MongoDB: run history** (finished runs only; read as single runs and as ranges of runs per workflow; deleted by age):

```js
// runs: one document per finished run, with its steps. Kept 13 months.
{ _id: "run_0192...", team_id, workflow_id, workflow_version: 7,
  status: "FAILED", trigger: "manual", owner_user_id,
  created_at, ended_at, duration_ms: 4210,
  steps: [
    { key: "fetch",  uses: "orders.list_orders@v1", status: "SUCCEEDED", attempts: 1, duration_ms: 310 },
    { key: "flag",   uses: "script:finance/flag_big_orders@1.2.0", status: "SUCCEEDED", attempts: 1, duration_ms: 480 },
    { key: "notify", uses: "mail.send@v1", status: "FAILED", attempts: 3,
      error: { type: "timeout", message: "mail did not answer in 30 s" } } ] }

// run_payloads: what went into and came out of each step. Kept 30 days.
{ _id: "run_0192...", created_at,
  steps: { fetch: { input: { since_hours: 24 }, output: { items: [ ... ] } },
           flag:  { input: { ... }, output: { count: 2, ids: ["84721", "84790"] } } } }
```

| Collection | Indexes | Serves |
|---|---|---|
| `runs` | `{team_id, workflow_id, created_at: -1}`, `{team_id, status, created_at: -1}`, TTL (13 months) | Run lists, time ranges per workflow, "my team's failed runs", step statistics |
| `run_payloads` | TTL (30 days) | Inputs and outputs in run detail, "re-run from the failed step" |

- **Range queries** are the main use: "runs of workflow X between 1 and 10 December", "failed runs of my team this week". Both indexes start with team or workflow and end with time.
- **Payloads are a separate collection** because MongoDB's TTL deletes whole documents: inputs and outputs expire after 30 days while the run and its step summary stay for 13 months.
- **The run ID is the document ID,** so an event delivered twice overwrites the same document.
- **Size at the design target:** about 1 TB. One 3-node replica set at the expected load; shard by team and workflow as it grows.
- **Why MongoDB:** each step's input and output is JSON of a different shape, which fits a document store; TTL indexes handle retention; range queries per workflow are fast with the indexes above. **Weaker at:** search inside payloads and heavy statistics over months. Both are later additions (section 4.1).
- **Access:** MongoDB is never exposed directly. The Platform API checks `authorize()` and always filters by team and workflow.

### 3.3 Extension mechanisms

Each kind of extension has one place to plug in, so the core stays small:

| Extension point | Who | Adds |
|---|---|---|
| Connector manifest | Service teams | A service's actions, generated from its OpenAPI or gRPC definition |
| Script step | Power users | Custom logic, shareable through the catalog |
| Template | Anyone | Reusable starting points |
| Trigger and step types | Platform team | New ways to start runs and new control flow |
| `authorize()` | Platform team | New access rules |
| Event bus subscription | Any team | Reactions to platform events: notifications, analytics |
| REST API and SDK | Developers | Everything the UI can do, from code |

---

## 4. Long-term maintainability

### 4.1 Platform evolution

**Phase 1: the core (first release).** Enough for both audiences to build real workflows:

- Visual builder (Simple and Advanced mode), read-only YAML view, templates and wizard.
- Step types `uses`, `if`, `for_each`, `set`, `script`.
- Internal microservice connectors (REST, gRPC adapter).
- Manual and API runs.
- **Versioning and export/import from day one:** immutable versions, rollback, YAML export and import. Retro-fitting versions later would mean migrating every running workflow.
- Run history and the failed-runs view.
- SSO, teams, service access; public REST API and the SDK; catalog with published scripts; documentation and playground.

**Phase 2: triggers and guidance.**

- Scheduled runs (cron), webhooks (with the public entry point), polling.
- Notifications users manage themselves: events, channels, digests (section 3.1.7). They arrive with the triggers, because that's when runs start with nobody watching.
- AI assistant for building and explaining.

**Phase 3: beyond internal services.**

- External SaaS connectors (MS Teams, Jira, Salesforce) with app and user connections (section 4.2).
- Event triggers and actions on the company's message bus.

**Phase 4: depth.**

- Sub-workflows and parallel branches.
- **Code workflows:** power users write a whole workflow in Python as a Temporal workflow, using the same activities (service actions, scripts). It runs in the sandbox.
- An analytics store fed from the event bus: a column-oriented database (e.g. ClickHouse) for statistics across months of runs, if MongoDB's aggregations become too slow.
- Search inside run payloads (Atlas Search or OpenSearch).

**Rules that keep evolution safe:**

- **Published versions are immutable,** and runs are pinned to their version. Changing a workflow never affects runs in progress.
- **`schemaVersion` in every definition.** The engine supports the current and previous schema versions. Drafts are migrated automatically; published versions are never rewritten.
- **Versioned actions and scripts** (`list_orders@v1`, `@1.2.0`). A breaking change is a new version; the old one is deprecated, not removed while anything uses it.
- **Usage index:** answers "what uses this?", so every deprecation reaches exactly the affected owners.
- **Versioned public API** (`/api/v1`) and SDK (its service functions are generated from connector manifests, so new actions appear automatically), contract tests for every supported schema version.
- **Database changes in expand/contract style:** add the new column, deploy code that handles both, remove the old one later.

### 4.2 Adding capabilities

Future capabilities and the parts of the system they touch. In every case the workflow format, the builder and the engine core stay the same.

| Capability | Phase | Touches |
|---|---|---|
| **Triggers: scheduled runs (cron), webhooks, polling** | 2 | Temporal schedules for cron and polling; a webhook ingress behind a separate public entry point |
| **Notifications** users manage | 2 | A notifier that consumes the event bus |
| **AI assistant** | 2 | A Platform API module with read access to the catalog, docs and run history |
| **External SaaS** (MS Teams, Jira, Salesforce) | 3 | Connector manifests and the `connections` table. OAuth 2.0: an app connection (the platform's bot) by default; a user connection with a stored refresh token when an action must come from the person. |
| **Event triggers and actions** on the company's message bus | 3 | A protocol adapter in the connector gateway and a new trigger type |
| **Sub-workflows, parallel branches** | 4 | New step types in the schema and the generic workflow |
| **Code workflows** written by hand in Python | 4 | Temporal workflows using the same activities, run in the sandbox |
| **Analytics** | 4 | A new consumer of the event bus that writes finished-run events into a column-oriented store (e.g. ClickHouse) for dashboards: success rate and duration per workflow, load per service, usage per team. The engine doesn't change. |
| **Search inside run payloads** | 4 | A search index (Atlas Search or OpenSearch) next to MongoDB |

### 4.3 Community and governance

**Community.** The goal is that power users' work lifts business users: a script written once becomes a step anyone can use.

| Shared item | Shared how | Example |
|---|---|---|
| Connector actions | Added by service teams and the platform team | `orders.list_orders@v1` |
| Published scripts | **By reference**, versioned. Users upgrade when they choose. | `script:finance/flag_big_orders@1.2.0` |
| Workflow templates | **By copy.** The copy belongs to the new team and remembers its origin. | "Daily refund report" |

- **Visibility:** team only, or company-wide.
- **Trust signals:** owner team, usage count ("used in 34 workflows"), last updated, and a **verified** badge for items the platform team has reviewed.
- **Deprecation:** an item can be marked deprecated with a replacement. Users see a warning in the builder; nothing breaks, because workflows pin versions.
- **Reuse is safe:** a shared script never grants extra access; it runs with the permissions of the workflow's owner.
- **People:** a champion per department who helps others and curates templates; an internal channel and office hours with the platform team; a monthly "workflow of the month".

**Governance.** Simple by default, with room to grow:

- **Ownership is always clear:** every workflow, script, template and connector has an owner team.
- **Access:** teams with roles plus per-service read/write grants. Service owners decide who may call their service.
- **Runs as owner:** no workflow can do more than its owner could do by hand.
- **Audit:** who published what, who granted what, every outbound call and whom it was for.
- **Hygiene:** workflows with no runs for 90 days are flagged to their owners.
- **Guardrails, not gatekeeping:** per-team limits, sandboxed scripts and the connector gateway make it safe to let everyone build without a review queue.
- **Who runs what:** the platform team owns Temporal, the workers, gateway, sandbox, catalog, docs and assistant; service teams own their connector manifests and limits; champions own templates in their area.

