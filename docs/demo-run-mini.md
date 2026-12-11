# Demo run: every question under every preset

This file is generated from `eval/demo/strategies-mini.json` by `uv run poe demo-transcript`; do not edit it by hand. It lists what the system answered, and the checks done by code, for every question and every RAG pipeline preset of one recording.

Recorded on **2026-12-10** (code `860ad0f+dirty`, prices of 2026-12-09): 8 questions under 10 presets, 80 runs, each once through the stateless orchestrator, so nothing was written to the database. Models, each with its reasoning effort and, after the arrow, its fallback: `gpt-5-mini (low) -> gpt-5-nano (minimal)` for classifier, conflict, generator, grader, reranker, rewriter, synthesis. Each question was classified once and every preset got that same routing, so the differences come from the pipeline, not from the classifier.

One run per question and preset, on small models: read it as a record of how each pipeline behaves, not as a benchmark. The three code checks need no model: the behaviour is the one the question expects, every expected document is cited, and exactly the expected domains were asked.

## Summary per preset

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

*Calls, tokens, latency and cost are per question, over the runs that finished (with shared routing the classifier call is made once per question, outside these numbers, so an out-of-scope question costs nothing here); cost uses the price table of 2026-12-09. One run per cell: a difference of one question between two presets is within the run-to-run noise.*

## The presets

| preset | what it does |
|---|---|
| `naive_2step` | Dense search, then generate. No grading, no retry, no conflict check. |
| `hybrid_2step` | Dense and keyword search, then generate. No grading, retry or conflict check. |
| `graded` | Hybrid search, an LLM grades the chunks, one wider retry, then generate. |
| `merged` | Like graded, but grading and answering happen in one model call. |
| `rewrite` | Like graded; a vague sub-question is rewritten into precise queries first. |
| `hyde` | Like graded; searches with an imagined answer passage (HyDE). |
| `rerank` | Like graded; an LLM reorders the retrieved chunks before grading. |
| `full` | Rewrite of vague sub-questions and LLM reranking on top of graded. |
| `retry_rewrite` | Like graded; the retry searches with an LLM-rewritten query. |
| `retry_hyde` | Like graded; the retry searches with an imagined answer passage (HyDE). |

## The questions

1. [multi-domain](#1-multi-domain): What's the process for deploying a new microservice and what compliance checks are needed?
2. [exact-id](#2-exact-id): What does ERR-5021 mean?
3. [vague](#3-vague): how do i know if a new update is safe to keep running?
4. [cross-domain-rule](#4-cross-domain-rule): How do I get temporary read access to the production database to debug an issue?
5. [conflict](#5-conflict): How many reviewers do I need for a hotfix to production?
6. [unanswerable](#6-unanswerable): How much can I claim for travel expenses when I visit a conference?
7. [out-of-scope](#7-out-of-scope): What's the weather in Paris?
8. [false-premise](#8-false-premise): Since vendors can start providing services once approved, can I skip legal checks?

## 1. multi-domain

**Question** (category `multi_domain`):

> What's the process for deploying a new microservice and what compliance checks are needed?

**Expected:** an answer; routed to technical, compliance; cites TECH-DEP-001, SEC-POL-001.

**Why it is in the demo:** two agents run in parallel; the deployment steps and the compliance gate each come from their own domain.

**Where it comes from:** assignment question 1 (data/probes/routing.yaml, assignment-deploy-compliance).

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 30.8 s, 3 model calls, 6,892 tokens

Answer:

> Below is a step‑by‑step deployment and compliance checklist for introducing a new microservice.
>
> Before you start (registration & repo)
> - Register the service in the Service Catalog (entry type SVC-REG) with the owning team, an on‑call rotation and a data classification label before deploying. [1][2]  
> - Create the repository from the svc‑template scaffold; this provides the Dockerfile, Helm chart skeleton and CI configuration. [1]
>
> Build & CI pipeline
> - The CI pipeline builds the container image and tags it with the commit SHA (tags such as latest are rejected). [3]  
> - The pipeline must pass a mandatory CI compliance gate that blocks releases if it fails; this gate includes container image scan, dependency licence check and security review sign‑off. [1][4]  
> - The image scanner (imgscan) must report no critical vulnerabilities; any high findings must have a ticket with a due date. [5][3]  
> - Dependency scanning must show no critical dependency vulnerabilities and no licences from the prohibited list (for example, strong copyleft licences in distributed code). [5]  
> - The secret scanner must find no credentials in source code, images, Helm values or CI variables. [5]  
> - Checks 1–4 (the main CI gate checks) cannot be waived by anyone. [4]
>
> Testing requirements
> - The Test stage must run unit tests, contract tests and a smoke test in the staging namespace. [3]  
> - Unit test coverage must be at least 80%. [2][3]  
> - A passing smoke test in staging is required before promotion. [2][3]
>
> Security & privacy reviews
> - A member of the security team must sign the security review in the portal; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and is planned for 3 working days. [5]  
> - If the service processes personal data, the DPO must screen it and, where required, a DPIA must be approved (CMP‑DPIA‑001). [2]
>
> Business & audit approvals
> - A new microservice is classified as a Normal change and requires a decision from the change advisory board (CAB); the CAB checks that compliance‑gate evidence is attached (BIZ‑CAB‑001). [6]  
> - The pipeline run, the approver and the deployed version must be recorded as an audit trail. [2]
>
> Deployment to staging and verification
> - Deploy to staging with Helm using helm upgrade --atomic; the release is rolled back automatically if readiness probes fail. [3]  
> - After deployment to staging, confirm smoke test passes and verify unit/contract test evidence and coverage. [2][3]
>
> Production rollout & rollback
> - Canary in production runs with 5% of traffic for 15 minutes per the canary procedure. [3]  
> - Full rollout increases traffic in steps to 25%, 50% and 100% with a five minute soak time between steps. [3]  
> - If you must rollback, the documented command is rollctl rollback <service> --to-previous and DB migrations must be backward compatible for one release. [2]  
> - After deployment, monitor the service dashboard for error rate and p95 latency for 30 minutes; update the Service Catalog entry with the deployed version and if anything looks wrong, roll back first and investigate afterwards. [7][2]
>
> Additional traceability & artifacts to attach
> - Attach evidence of the CI compliance gate passing (image scan, dependency/license check, secret scan) and the security review sign‑off to the CAB submission. [1][5][6]  
> - Ensure any high image vulnerabilities have tickets with due dates and that secret scanning reports are clean. [5]  
> - Record the pipeline run, approver and deployed version in the audit trail. [2]
>
> Verification
> - The compliance and technical findings above have medium confidence; please verify them with your security, compliance and platform owners before relying on them operationally.
>
> Missing information
> - None (all requested parts had findings available).
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 30.1 s, 3 model calls, 6,926 tokens

Answer:

> Summary process (high level steps you should follow)
>
> 1) Register the service before any build or deploy
> - Register the service in the Service Catalog (entry type SVC-REG) with an owning team, an on‑call rotation and a data classification label before deploying to any environment [1].  
> - If the service will process personal data, have the DPO screen it and, where required, obtain an approved DPIA before first production run [2].  
> - Record the service’s processing in the technical/privacy register before first production run; the security review will check the design matches that register [3][4].
>
> 2) Create the repository and scaffold
> - Create the repository from the svc-template scaffold which includes a Dockerfile, Helm chart skeleton and CI configuration [1].
>
> 3) Build and tag the image
> - The CI build stage must build the container image and tag it with the commit SHA (tags such as “latest” are rejected) [5].
>
> 4) Automated tests and scans (required before promotion)
> - Run unit tests, contract tests and a smoke test in the staging namespace as part of the pipeline; unit test coverage must be at least 80% and a passing staging smoke test is required [5][2].  
> - Run the image scanner (imgscan) and ensure it reports no critical vulnerabilities [5][3].  
> - Perform a dependency scan and licence check ensuring no critical dependency vulnerabilities and no prohibited licences (strong copyleft) are present in distributed code [3].  
> - Run a secrets scan to ensure no credentials are present in source code, images, Helm values or CI variables [3].
>
> 5) Security review and sign‑off
> - For a new microservice obtain a mandatory security review sign‑off by a security team member; the review covers authentication, rate limits, encryption, logging and the data flow diagram, and the sign‑off is recorded in the portal (plan 3 working days) [3].  
> - Record the security review sign‑off in the portal as required by the compliance gate [3].
>
> 6) CI compliance gate (blocks release on failure)
> - The pipeline’s mandatory compliance gate blocks release on failure and requires: a container image scan with no critical vulnerabilities and tickets for high findings, a dependency scan and licence check with no critical vulnerabilities and no prohibited licences, and a secrets check with no credentials found [3][1].  
> - The security review sign‑off is also required by the compliance gate for new services [1][3].
>
> 7) Deploy to staging and verification
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [5].  
> - Perform the mandated smoke test in staging and confirm the required unit test coverage before proceeding [5][2].
>
> 8) Promote to production (canary then full rollout)
> - Promote to production via a canary: start with 5% of traffic for 15 minutes per the canary and rollback procedure [5].  
> - If the canary is healthy, increase traffic to 25%, 50% and 100% in steps with a five minute soak time between steps [5].  
> - After deployment monitor the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version; if anything looks wrong roll back first and investigate afterwards [6][5].
>
> 9) Rollback and rollback plan
> - Maintain a documented rollback plan which references using rollctl rollback <service> --to-previous and states DB migrations are backward compatible for one release [2].  
> - All rollbacks (every rollctl rollback) must be audited as part of the pipeline/audit trail requirements [7].
>
> 10) Audit logging and evidence capture
> - The pipeline must record an audit trail including the pipeline run, who started it, the approver(s), the deployed version and the compliance gate results as mandatory audit events produced by the CI pipeline [3][7].  
> - Deployments and pipeline runs (including commit SHA, approvers and compliance gate results) and rollbacks must be audited [7].  
> - Approvals entered in the approval portal (including CAB decisions) are audit events and must be recorded [7].  
> - Test evidence required before deployment includes unit test coverage >= 80% and a passing smoke test in staging [2].
>
> Compliance checklist (items that must be satisfied before production release)
> - Service Catalog registration with owner, on‑call rotation and data classification label [1][2].  
> - Security review sign‑off recorded in the portal (mandatory for new services; ~3 working days) [3].  
> - DPO screening and DPIA approved if personal data is processed [2].  
> - Container image scan with no critical vulnerabilities and documented tickets for high findings [3].  
> - Dependency scan and licence check: no critical dependency vulnerabilities and no prohibited licences (strong copyleft) [3].  
> - Secrets scan: no credentials in code, images, Helm values or CI variables [3].  
> - Unit test coverage >= 80% and passing staging smoke test [5][2].  
> - Documented rollback plan and confirmation DB migrations are backward compatible for one release [2].  
> - Compliance gate and all approvals recorded in pipeline audit events and approval portal [3][7].
>
> Verification
> - The compliance findings have medium confidence and should be verified before relying on them operationally [3][2][7].  
> - The technical process findings have medium confidence and should also be verified before use in production procedures [1][5][6].
>
> Not available
> - (none)
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 36.5 s, 6 model calls, 12,371 tokens

Answer:

> Below is a step-by-step deployment process for a new microservice with the compliance checks you must complete; verify the compliance findings below (they have medium confidence). [1]
>
> 1) Register service before any build or deployment
> - Register the service in the Service Catalog (entry type SVC-REG) and include an owner, an on-call rotation and a data classification label before deploying. [2][3]
>
> 2) Create repository and scaffold
> - Create the repository from the svc-template scaffold which includes a Dockerfile, Helm chart skeleton and CI configuration. [2]
>
> 3) CI build and image tagging
> - The CI pipeline builds the container image and tags it with the commit SHA (tags such as "latest" are rejected). [4]
>
> 4) Automated scans and tests in CI
> - Unit tests, contract tests and a smoke test run in the Test stage; unit test coverage must be at least 80%. [4][3]  
> - The image scanner (imgscan) must report no critical vulnerabilities; any high findings must have a ticket with a due date. [4][1]  
> - Dependency scan and license check must show no critical dependency vulnerabilities and no licenses from the prohibited list (strong copyleft licences in distributed code). [1]  
> - The secrets scanner must find no credentials in source code, images, Helm values or CI variables. [1]
>
> 5) Mandatory compliance gate (CI stage)
> - A mandatory compliance gate is enforced as a CI pipeline stage; it blocks the release if it fails. [5][2]  
> - The compliance gate enforces container image scan results, dependency licence check and security review sign-off. [2][1]  
> - Test evidence is required in the pipeline (unit test coverage >= 80% and a passing smoke test in staging). [3]
>
> 6) Security review and privacy checks
> - Obtain security review sign-off by a member of the security team; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram, and the review follows a 3 working day plan. [1]  
> - If the service processes personal data, the Data Protection Officer (DPO) must screen it and, where required, a Data Protection Impact Assessment (DPIA) must be approved. [3]  
> - New services must record their processing before first production run (privacy by design, technical reference TECH-DATA-001) and the security review checks that the design matches the register. [1][6]
>
> 7) Change approval and CAB
> - A new microservice is a Normal change and requires a CAB decision; the CAB will check that compliance gate evidence is attached. [7]
>
> 8) Deployment to staging
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail. [4]  
> - Run the required smoke test in the staging namespace as part of the Test stage. [4][3]
>
> 9) Canary and production rollout
> - Canary in production: start at 5% of traffic for 15 minutes per the canary procedure (TECH-DEP-002). [4]  
> - Full rollout increases traffic to 25%, 50% and 100% in steps, with a five minute soak time between steps. [4]
>
> 10) Verification after deployment and rollback policy
> - After deployment, monitor the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version. [8]  
> - If anything looks wrong after deployment, roll back first and investigate afterwards; rollbacks (every rollctl rollback) are recorded as audit events. [8][9]
>
> 11) Audit trails and mandatory records
> - The pipeline must record an audit trail of the pipeline run, who started it, the approver(s), the commit SHA, the compliance gate results and the deployed version; deployment audit trails are mandatory and produced by the CI pipeline. [1][9]  
> - Audit events that must be recorded include deployments and pipeline runs, rollbacks, approvals in the approval portal (including CAB decisions), access and privilege changes, secret operations, access to Confidential/Restricted data by humans, authentication events, and deletion jobs/data subject requests. [9]
>
> 12) Service Catalog finalization
> - Ensure the Service Catalog entry includes the owner, on-call rotation, data classification label, and is updated with the deployed version after successful deployment. [2][3][8]
>
> Verification reminder
> - The compliance findings are of medium confidence and should be verified with the compliance/security teams before relying on them. [1]
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, SEC-POL-004, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 38.8 s, 4 model calls, 10,975 tokens

Answer:

> Process overview — prerequisites and registration
> - Register the service in the Service Catalog (entry type SVC-REG) including an owning team, on-call rotation and a data classification label before any production deployment [1][2].  
> - Create the repository from the svc-template scaffold which includes the Dockerfile, Helm chart skeleton and CI configuration [1].  
> - Ensure the service is recorded in the processing register before its first production run; the security review will check that the design matches the register (TECH-DATA-001 and BIZ-DATA-001) [3].
>
> CI/CD pipeline and build/test steps
> - The pipeline must build a container image and tag it with the commit SHA; tags such as latest are rejected [4].  
> - Run unit tests, contract tests and a smoke test in the staging namespace; unit test coverage must be at least 80% [4][2].  
> - The image scanner (imgscan) must report no critical vulnerabilities during the scan stage [4][5].  
> - The compliance gate (a CI pipeline stage) must pass container image scan (no critical vulnerabilities; high findings must have a ticket with a due date), dependency and licence checks (no critical dependency vulnerabilities and no prohibited licences), and a secrets check (no credentials in source, images, Helm values or CI variables); a failed gate blocks the release [5][1].  
>
> Security review, privacy and approvals
> - Obtain a security review sign-off by a security team member; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and takes 3 working days [5].  
> - If the service processes personal data, the Data Protection Officer (DPO) must screen it and, where required, an approved Data Protection Impact Assessment (DPIA) is mandatory [2].  
> - New services must record their processing before first production run; the security review verifies privacy-by-design alignment between technical and business records (TECH-DATA-001 and BIZ-DATA-001) [3].  
> - A new microservice is treated as a Normal change requiring a CAB decision; the CAB checks that compliance gate evidence is attached and does not repeat the technical review [6].  
> - Checks 1–4 in the Production Change and Deployment Compliance Policy cannot be waived by anyone [7].
>
> Deployment promotion, canary and full rollout
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [4].  
> - For production, run a canary routing 5% of traffic for 15 minutes as described; follow the canary and rollback procedure in TECH-DEP-002 [4].  
> - Perform the full rollout by increasing traffic in steps to 25%, 50% and 100% with a five-minute soak time between steps [4].  
> - After deployment, monitor the service dashboard for error rate and p95 latency for 30 minutes, update the Service Catalog entry with the deployed version, and if anything looks wrong, roll back first and investigate afterwards [8][2].
>
> Rollback and compatibility
> - Document a rollback plan that specifies using rollctl rollback <service> --to-previous and state that DB migrations must be backward compatible for at least one release [2].  
>
> Audit, logging and test evidence
> - Maintain an audit trail recording pipeline run, who started it, the approver(s), compliance gate results and the deployed version; deployments, rollbacks and approvals must be audited [2][9].  
> - Provide test evidence: unit test coverage >= 80% and a passing smoke test in staging [2].  
>
> Access and runtime controls
> - Default production access for on-call engineers is read-only; elevated access requires a just-in-time request approved by the service owner and is time-limited [10].  
> - Database write access is allowed only via approved migrations or with approval from the service owner and Head of Security [10].  
> - Access to Restricted data requires written approval from the data owner and must name the specific individuals allowed [10].  
>
> Compliance checklist summary (required before release)
> - Compliance gate passed: image scan, dependency/licence checks, secrets check [5].  
> - Security review sign-off completed (3 working days for new service) [5].  
> - Service Catalog registration with owner, on-call rotation and data classification [2][1].  
> - If personal data processed: DPO screening and DPIA if required [2].  
> - Processing recorded in register and design matches register [3].  
> - Audit trail and test evidence attached (>=80% unit coverage, passing staging smoke test, rollback plan) [2][9].  
> - CAB approval for the Normal change with compliance evidence attached [6].  
> - Remember: Checks 1–4 in the Production Change and Deployment Compliance Policy cannot be waived [7].
>
> Verification
> - These technical and compliance findings have medium confidence and should be verified before you rely on them or proceed with deployment [5][11].
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, SEC-POL-004, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 38.9 s, 7 model calls, 14,091 tokens

Answer:

> Below is a single, ordered deployment checklist that combines the technical steps and the compliance checks you must complete before and during a new microservice deployment. Verify the items below (see final sentence).  
>
> 1) Register the service and owner details before coding or deploying: register the service in the Service Catalog (entry type SVC-REG) with an owning team, an on-call rotation and a data classification label, and record processing before the first production run so the security review can check the design against the data processing register [1][2][3][4].  
> 2) Create the repository from the scaffold: create the repo from the svc-template scaffold, which contains the Dockerfile, Helm chart skeleton and CI configuration [1].  
> 3) Implement code, tests and CI configuration: implement the service, ensure unit tests, contract tests and smoke tests exist, and target at least 80% unit test coverage [5][2].  
> 4) Prepare database and rollback requirements: document a rollback plan (example command: rollctl rollback <service> --to-previous), and make database migrations backward compatible for at least one release [2].  
> 5) Build and tag images in CI: the CI pipeline builds the container image and must tag it with the commit SHA (tags such as latest are rejected) [5].  
> 6) Compliance gate in CI (blocking): the pipeline must pass a mandatory compliance gate before release; a failed gate blocks the release and checks 1–4 cannot be waived [1][3][6].  
> 7) Automated scans required in the gate: the compliance gate must include a container image scan with no critical vulnerabilities (and tickets for high findings), a dependency scan and licence check, and a secrets scan that finds no credentials in code, images, Helm values or CI variables [3][5].  
> 8) Image scanner specifics: the image scanner (imgscan) must report no critical vulnerabilities [5].  
> 9) Security review and mandatory sign-off: obtain a security review sign-off by a member of the security team; for a new microservice the review must cover authentication, rate limits, encryption, logging and the data flow diagram, and includes a 3 working day plan [3].  
> 10) Personal data screening and DPIA: if the service processes personal data, the DPO must screen it and, where required, a DPIA must be approved before deployment [2].  
> 11) Test evidence before promoting: ensure unit test coverage is at least 80% and a passing smoke test in staging is available as test evidence [2].  
> 12) Deploy to staging with safe upgrade: deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [5].  
> 13) Staging verification: run the smoke test in staging and confirm staging results before promoting to production [5][2].  
> 14) Canary in production: perform a canary by routing 5% of traffic to the new version for 15 minutes following the canary and rollback procedure (TECH-DEP-002) [5].  
> 15) Gradual full rollout: increase traffic to 25%, 50% and then 100% in steps with a five-minute soak time between steps [5].  
> 16) Post-deployment verification and catalog update: after deployment, check the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version [7].  
> 17) If issues appear, roll back first: if anything looks wrong after deployment, roll back first and investigate afterwards [7].  
> 18) Audit trail and required recorded items: ensure the deployment audit trail is recorded by the CI pipeline including the pipeline run, who started it, the commit SHA, the approvers, the compliance gate results and the deployed version; record audit events for deployments/pipeline runs, rollbacks, access and privilege changes, secret operations, approvals in the approval portal (including CAB decisions), deletion jobs and data subject requests, and authentication events [2][8].  
> 19) Audit store properties and access controls: audit logs must be written to a separate append-only store (readable but not editable), clocks must be synchronised, access to the audit store must be limited to Security, Internal Audit and the DPO, and every query of the store must itself be audited [9].  
> 20) Production access rules and elevated access process: by default grant on-call engineers of the owning team read-only access to dashboards/logs/traces; require just-in-time requests approved by the service owner for up to 4 hours for elevated access (shell, kubectl exec, DB read); require database write access only via approved migrations or manual writes approved by the service owner and the Head of Security; allow break-glass only during SEV-1 approved by the incident commander and reviewed by Security [10].  
>
> Verification and confidence: the technical and compliance findings used here are medium confidence and should be verified against your current internal policies and the referenced tooling/configuration before relying on them for production release decisions [Technical findings: medium confidence][Compliance findings: medium confidence] [5][1][3][2].
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, TECH-DEP-001, TECH-DEP-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 37.4 s, 8 model calls, 14,432 tokens

Answer:

> Below is a single end-to-end checklist you can follow to deploy a new microservice, with the mandatory compliance checks you must satisfy at each step.
>
> 1) Register and scaffold the service
> - Register the service in the Service Catalog (entry type SVC-REG) with an owning team, an on-call rotation and a data classification label before deploying [1][2].  
> - Create the repository from the svc-template scaffold (it includes a Dockerfile, Helm chart skeleton and CI configuration) [1].
>
> 2) Build and test in CI
> - The CI pipeline builds the container image and tags it with the commit SHA (tags such as latest are rejected) [3].  
> - Run unit tests, contract tests and a smoke test in the staging namespace; unit test coverage must be at least 80% [3][2].  
> - The image scanner (imgscan) must report no critical vulnerabilities during the scan stage [3][4].  
>
> 3) Mandatory compliance gate (blocks release if failed)
> - Every change, including a new microservice, must pass the compliance gate in the CI pipeline; a failed gate blocks the release and checks 1–4 cannot be waived [5][4].  
> - Compliance gate checks include: container image scan (no critical vulnerabilities; any high findings must have a ticket with a due date) [4].  
> - Compliance gate checks include: dependency scan and licence check (no critical dependency vulnerabilities and no licences from the prohibited list) [4].  
> - Compliance gate checks include: secrets scanning (no credentials in source, images, Helm values or CI variables) [4].  
> - Compliance requires a security review sign-off by a member of the security team; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and you should plan for about 3 working days for this review [4].  
> - New services must record their processing (privacy-by-design) and the security review checks that the design matches the register [4][6].  
> - If the service processes personal data the DPO must screen it and, where required, a DPIA must be approved [2].  
> - Test evidence is required as part of compliance (minimum 80% unit test coverage and a passing smoke test in staging) [2].  
> - A documented rollback plan is required (for example: use 'rollctl rollback <service> --to-previous') and any database migrations must be backward compatible for one release [2].  
> - The pipeline must record an audit trail: the pipeline run, who started it, the approver(s), the compliance gate results and the deployed version [5][2][7].  
> - Deployments, pipeline runs, rollbacks and approvals (including CAB decisions and approval-portal approvals) are events that must be audited [7].
>
> 4) Deploy to staging
> - Deploy to staging using helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [3].  
>
> 5) Canary and promotion to production
> - Start a canary in production sending 5% of traffic for 15 minutes [3].  
> - The canary is promoted automatically by rollctl when, for 15 minutes, error rate (HTTP 5xx) is below 1%, p95 latency is no more than 20% above the stable version, and there are no new alerts of severity SEV-2 or higher [8].  
> - After a successful canary, perform a full rollout by increasing traffic to 25%, 50% and 100% in steps, with a five minute soak time between steps [3].
>
> 6) Verification, post-deploy checks and catalog update
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version [9].  
> - If anything looks wrong after deployment, roll back first and investigate afterwards [9].
>
> 7) Additional mandatory items to complete before/after release
> - Service registration is mandatory and must include an owner, on-call rotation and data classification label [2][1].  
> - New services must document their processing (privacy-by-design) and the security review will verify that the design matches the register [4][6].  
> - The CI pipeline must record the required audit trail and the specified events must be auditable (pipeline runs, rollbacks, approvals, CAB decisions) [5][7][2].  
>
> Verification recommendation
> - The compliance findings summarized above have medium confidence; please verify the compliance details with the security/compliance team before relying on them for a release [4][2].
>
> If you want, I can convert this checklist into a runnable checklist file (e.g., markdown or a CI job checklist) or map each step to the exact CI and rollctl commands you should use.
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-009, TECH-CI-001, TECH-DEP-001, TECH-DEP-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 42.5 s, 8 model calls, 18,627 tokens

Answer:

> Below is a single, ordered deployment process for a new microservice with the compliance checks you must satisfy at each step.
>
> 1) Pre‑deployment prerequisites and registrations
> - Register the service in the Service Catalog with an owner, an on‑call rotation and a data classification label before deployment [1].  
> - If the service processes personal data, the DPO must screen it and, where required, a DPIA must be approved [1].  
> - For a new microservice schedule a security review covering authentication, rate limits, encryption, logging and the data flow diagram; plan for 3 working days for that review and obtain security team sign‑off [2].  
> - Ensure the change is treated as a Normal change and request a decision from the CAB; the CAB will check that the compliance gate evidence is attached [3].  
> - Obtain two repository approvals for the production change: one from a code owner of the service and a second reviewer who is not the author and not the first approver; record these approvals in the repository [4].  
> - Prepare and document a rollback plan that references using rollctl rollback <service> --to-previous and confirms DB migrations are backward compatible for one release [1].  
>
> 2) CI build and static checks
> - The CI pipeline builds the container image and tags it with the commit SHA (tags such as `latest` are rejected) [5].  
> - Run unit tests with at least 80% line coverage and ensure unit tests pass [5][6].  
> - Run static analysis and formatting checks as part of CI [6].  
>
> 3) Dependency, image, and secrets scans (CI compliance gate)
> - Run a dependency vulnerability scan and licence check; there must be no critical dependency vulnerabilities and no licences on the prohibited list (e.g., strong copyleft licences in distributed code) [2].  
> - Run the container image scan (imgscan); imgscan must report no critical vulnerabilities and any high findings must have a ticket with a due date [2].  
> - The secrets scanner must find no credentials in source code, images, Helm values or CI variables [2].  
> - CI must perform a dependency vulnerability scan where critical findings fail the build [6].  
>
> 4) Security review sign‑off and test evidence
> - Obtain the security team sign‑off required by the compliance gate for the new microservice (see step 1) [2].  
> - Provide test evidence: unit test coverage (≥80%) and a passing smoke test in staging [1].  
>
> 5) Pipeline audit and approvals recording
> - Ensure the pipeline records an audit trail of the pipeline run, the approver and the deployed version as part of mandatory checks [1][7].  
> - Deployment and pipeline run events (who started the run, commit SHA, approvers, compliance gate results and deployed version) must be audited and are produced by the CI pipeline for every run [7].  
>
> 6) Deploy to staging and verification
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [5].  
> - Run contract tests and a smoke test in the staging namespace and confirm the smoke test passes [5].  
>
> 7) Canary in production and promotion criteria
> - Start a canary in production that receives 5 percent of traffic for 15 minutes [5].  
> - Promote the canary automatically after 15 minutes only if: error rate (HTTP 5xx) is below 1 percent, p95 latency is not more than 20 percent above the stable version, and there are no new SEV‑2‑or‑higher alerts [8].  
>
> 8) Full rollout
> - After canary promotion, increase traffic in steps to 25, 50 and 100 percent with a five minute soak time between steps [5].  
> - Note that after a full rollout the previous version stays deployed (scaled to zero) for 24 hours, so a rollback can be performed quickly [9].  
>
> 9) Rollback procedure
> - To perform a manual rollback run rollctl rollback <service> --to-previous and confirm in the dashboard that traffic is back on the previous version [10].  
>
> 10) CAB and final compliance checks
> - Ensure the CAB decision for the Normal change is obtained and that the CAB confirms the compliance gate evidence is attached before final production deployment [3].  
>
> Mandatory items you must supply or verify before/during deployment
> - Service Catalog registration with owner, on‑call and data classification [1].  
> - Security review sign‑off for the new microservice (3 working days) [2].  
> - No critical findings in imgscan and no critical dependency vulnerabilities; prohibited licences must not be present [2].  
> - Secrets scanner clean (no credentials in code, images, Helm values or CI variables) [2].  
> - Unit test coverage ≥80% and a passing staging smoke test [1].  
> - Two repository approvals (code owner + second non‑author reviewer) recorded in the repo [4].  
> - Audit trail of pipeline run, approver, compliance gate results and deployed version produced by the CI pipeline [1][7].  
> - CAB decision for the Normal change with compliance evidence attached [3].  
>
> Parts not available here
> - None.

#### `full`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-CI-001, TECH-DEP-001, TECH-DEP-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 37.1 s, 9 model calls, 19,281 tokens

Answer:

> Below is a single end-to-end deployment checklist (steps in order) plus the compliance checks that must be satisfied before and during release. Verify the compliance items below (they are medium-confidence findings) before relying on them in audit or governance processes [1][2][3][4].
>
> Preliminary registration and repo scaffold
> - Register the service in the Service Catalog (entry type SVC-REG) with an owning team, an on-call rotation and a data classification label before deploying the service [5][2].  
> - Create the repository from the svc-template scaffold; it contains the Dockerfile, Helm chart skeleton and CI configuration [5].
>
> Build and CI pipeline
> - The CI pipeline builds the container image and tags it with the commit SHA; tags such as "latest" are rejected [6].  
> - Required CI checks include static analysis/formatting, dependency vulnerability scanning (critical findings fail the build), and a container image scan (imgscan) [7].  
> - Build and unit tests must achieve at least 80% line coverage before promotion [6][7].  
> - Dependency scans must show no critical dependency vulnerabilities and no licence on the prohibited list (e.g., strong copyleft licences for distributed code) [1].  
> - Secrets scanning must find no credentials in source code, images, Helm values or CI variables [1].  
> - The image scanner (imgscan) must report no critical vulnerabilities; high findings must have a ticket with a due date [6][1].  
> - The pipeline must pass a mandatory compliance gate (including container image scan, dependency licence check and security review sign-off); a failed gate blocks the release [5][1].
>
> Security review and data protection
> - A security review sign-off by a security team member is required; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and the review is planned for 3 working days [1].  
> - If the service processes personal data the DPO must screen it and, where required, a Data Protection Impact Assessment (DPIA) must be approved [2].
>
> Approvals and audit trail
> - Every production change requires two approvals recorded in the repository: one approval by a code owner of the service and a second reviewer who is not the author and not the first approver; chat or e-mail approvals do not count [3].  
> - Both approvals, the commit SHA and the deployment time must be written to the audit log; a change with fewer than two recorded approvals is reported as a policy violation and rolled back [4].  
> - The pipeline run, the approver and the deployed version must be recorded as an audit trail [2].
>
> Staging deployment and verification
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [6].  
> - Run a smoke test in the staging namespace as part of the Test stage and require a passing smoke test before promoting [6][2].  
> - Keep test evidence: unit test coverage ≥ 80% and a passing staging smoke test must be retained [2][6][7].
>
> Production canary and rollout
> - Start a canary in production by sending 5% of traffic for 15 minutes; promotion is automatic when canary health criteria hold [6][8].  
> - Canary health criteria for automatic promotion are: HTTP 5xx error rate below 1 percent, p95 latency ≤ 20% above the stable version, and no new alert of severity SEV-2 or higher for 15 minutes [8].  
> - After canary promotion, perform a full rollout increasing traffic in steps to 25%, 50% and 100% with a five minute soak time between steps [6].
>
> Rollback and compatibility
> - Maintain a documented rollback plan using the command rollctl rollback <service> --to-previous and include a statement that DB migrations are backward compatible for one release [2].  
> - If a change is applied with fewer than two recorded approvals it is reported as a policy violation and rolled back [4].
>
> Other mandatory items to record or track
> - Register the service owner and on-call rotation in the Service Catalog and apply the data classification label [2][5].  
> - Record the pipeline run, approver(s) and deployed version as part of the audit trail [2][4].
>
> Verification required
> - The compliance findings above are medium confidence and should be independently verified before final sign-off or audit submission [1][2][3][4].
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 38.3 s, 6 model calls, 13,099 tokens

Answer:

> Below is a single, ordered deployment process that combines the technical steps with the compliance checks you must satisfy before and during release.
>
> 1) Pre‑deployment registration and repo scaffold
> - Register the service in the Service Catalog (entry type SVC-REG) and include an owning team, an on‑call rotation and a data classification label before deploying. [1][2]  
> - Create the repository from the svc-template scaffold; the scaffold includes a Dockerfile, Helm chart skeleton and CI configuration. [1]
>
> 2) Implement required tests and artifacts
> - Ensure unit tests meet the minimum 80% coverage requirement and implement contract tests; plan to produce a passing smoke test for staging. [2][3]  
> - Ensure the code and CI do not contain credentials in source, images, Helm values or CI variables by running secrets scanning. [4]
>
> 3) CI build and image tagging
> - The CI pipeline builds the container image and tags it with the commit SHA (tags such as latest are rejected). [3]  
> - The pipeline must record who started the run, the commit SHA, the approvers, the compliance gate results and the deployed version so a deployment audit trail exists for every run. [2][5]
>
> 4) Mandatory compliance gate (this is a CI pipeline stage and failure blocks release)
> - The compliance gate is mandatory and a failed gate blocks the release. [4][6][1]  
> - The gate must include a container image scan that reports no critical vulnerabilities and tracks high findings (SEC‑POL‑005). [4]  
> - The gate must include dependency scanning and licence checks so there are no critical dependency vulnerabilities and no licences on the prohibited list (strong copyleft). [4]  
> - The gate must include secrets scanning to ensure no credentials are present in code, images, Helm values or CI variables (SEC‑POL‑002). [4]  
> - The gate requires a security review sign‑off by a member of the security team; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and should be planned for 3 working days. [4]  
> - Nobody can waive the core compliance gate checks (the container scan, dependency/license scan, secrets scan and security review sign‑off). [6]
>
> 5) Privacy / data protection and design registration
> - If the service processes personal data the DPO must screen it and, where required, a DPIA must be approved prior to deployment. [2]  
> - New services must record their processing before the first production run and the security review will check that the design matches the register (privacy‑by‑design). [7]
>
> 6) Staging deployment and smoke test
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail. [3]  
> - Execute the smoke test in the staging namespace and require it to pass before promoting. [3][2]
>
> 7) Production promotion (canary then stepped rollout)
> - Perform a canary in production by routing 5% of traffic for 15 minutes as documented; refer to the canary and rollback procedure in TECH‑DEP‑002. [3]  
> - After a successful canary, increase traffic in steps to 25%, 50% and 100% with a five minute soak time between steps. [3]
>
> 8) Post‑deployment verification and monitoring
> - After deployment, monitor the service dashboard for error rate and p95 latency for 30 minutes. [8]  
> - Update the Service Catalog entry with the deployed version after a successful deployment. [8][2]
>
> 9) Rollback and incident handling
> - If anything looks wrong after deployment, roll back first and investigate afterwards. [8]  
> - Audit logging must record rollbacks, access/privilege changes, secret operations, access to Confidential/Restricted data by humans, authentication events, approvals in the portal (including CAB decisions), and deletion/data subject request jobs. [5]
>
> 10) Test evidence and audit retention
> - Keep evidence that unit test coverage met at least 80% and that the smoke test passed in staging, as these are required test artifacts. [2]  
> - The CI pipeline produces the deployment audit trail entries (who started the run, commit SHA, approvers, compliance gate results and deployed version). [2][5]
>
> Summary of non‑waivable items and approvals to verify before release
> - The compliance gate is mandatory and blocks release on failure; its core checks (image scan for no critical vulnerabilities, dependency licence/vulnerability checks, secrets scanning, and security review sign‑off) cannot be waived. [4][6]  
> - If personal data is processed, ensure DPO screening and DPIA approval where required, and confirm the processing is recorded before first production run. [2][7]
>
> Parts not addressed above
> - (none)

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-DATA-001, SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 38.2 s, 6 model calls, 12,912 tokens

Answer:

> Below is an ordered deploy checklist (steps to perform) and the mandatory compliance checks to complete before approving a new microservice deployment. Each sentence cites the supporting finding(s); please verify the compliance items below. [1]
>
> Deploy process (ordered steps)
> 1. Register the service in the Service Catalog (entry type SVC-REG) with an owning team, an on-call rotation and a data classification label before any builds. [2]  
> 2. Create the repository from the svc-template scaffold which provides the Dockerfile, Helm chart skeleton and CI configuration. [2]  
> 3. Commit code; the CI pipeline builds a container image and tags it with the commit SHA (tags such as latest are rejected). [3]  
> 4. Run unit tests, contract tests and a staging smoke test; ensure unit test coverage is at least 80%. [3]  
> 5. The image scanner (imgscan) must report no critical vulnerabilities as part of the pipeline build step. [3]  
> 6. The CI pipeline must run the mandatory compliance gate (including container image scan, dependency licence check and security review sign-off); a failed gate blocks the release. [2]  
> 7. Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail. [3]  
> 8. Execute the passing smoke test in staging and record the test evidence. [4]  
> 9. Perform a production canary at 5% of traffic for 15 minutes according to the canary and rollback procedure. [3]  
> 10. If the 5% canary is successful, increase traffic in steps to 25%, 50%, then 100%, using a five minute soak time between each step. [3]  
> 11. After deployment (or a canary), check the service dashboard for error rate and p95 latency for 30 minutes. [5]  
> 12. If anything looks wrong after deployment, roll back first and investigate afterwards; use the rollback procedure (including the command rollctl rollback <service> --to-previous as documented). [5][4]  
> 13. Update the Service Catalog entry with the deployed version after a successful deploy. [5]
>
> Mandatory compliance checks and evidence required before production
> - Container image scan: the compliance gate requires no critical vulnerabilities and tracked high findings. [1]  
> - Dependency scan and licence check: the compliance gate requires no critical dependency vulnerabilities and no prohibited licences (strong copyleft). [1]  
> - Secrets scan: the secret scanner must find no credentials in source, images, Helm values or CI variables. [1]  
> - Security review sign-off: a security team member must sign off; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram and is planned for 3 working days. [1]  
> - Service registration evidence: the service must be registered in the Service Catalog with owner, on-call rotation and a data classification label. [4][2]  
> - Data protection screening: if the service processes personal data, the DPO must screen it and where required a DPIA must be approved. [4]  
> - Registering processing and privacy-by-design linkage: new services must record their processing before first production run and the security review checks that the design matches the register. [1][6]  
> - Audit trail and CI pipeline records: the pipeline must record the pipeline run, who started it, the approver and the deployed version. [4][7]  
> - Audit logging scope: audit logging must include deployments and pipeline runs, rollbacks, access and privilege changes, secret operations, approvals in the approval portal, and access to Confidential or Restricted data. [7]  
> - Test evidence: unit test coverage of at least 80% and a passing smoke test in staging are mandatory. [4]  
> - Rollback plan documentation: a rollback plan must be documented, including the documented rollback command and a statement that DB migrations are backward compatible for one release. [4]  
> - Change approval: the new microservice is a Normal change that requires a CAB decision; the CAB checks that compliance gate evidence is attached. [8]  
> - The compliance gate also requires a dependency licence check and the secret scanner checks listed above as part of CI gating. [1][2]
>
> Other operational/verification requirements
> - The CI pipeline must tag builds with the commit SHA and reject non-SHA tags such as latest. [3]  
> - Deployments to staging should use Helm --atomic for automatic rollback on readiness failure. [3]  
> - Monitor error rate and p95 latency for 30 minutes post-deploy. [5]
>
> Verification note
> - The compliance findings summarized above should be verified (they have medium confidence). [1]
>
> Confidence is medium: please verify the cited sources.

## 2. exact-id

**Question** (category `exact_id`):

> What does ERR-5021 mean?

**Expected:** an answer; routed to technical; cites TECH-API-002.

**Why it is in the demo:** an identifier is matched by the keyword leg; dense-only search (naive_2step) can miss it.

**Where it comes from:** data/probes/calibration.yaml, cal-gateway-timeout.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 10.3 s, 2 model calls, 2,377 tokens

Answer:

> What ERR-5021 means
> - ERR-5021 is an error returned with HTTP status 504 (Gateway Timeout) [1].  
> - It indicates a downstream service or dependency did not answer in time (gateway timeout) [1][2].  
>
> Immediate first action
> - The documented first action is to check the downstream service health and its latency [1].  
>
> Verification
> - These findings have medium confidence and should be verified against your service’s documentation and logs before taking further remediation steps [1].
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 8.7 s, 2 model calls, 2,156 tokens

Answer:

> Answer — meaning and first actions
>
> - ERR-5021 indicates a 504 Gateway timeout caused when a downstream service did not answer within 5 seconds [1].  
> - Seeing ERR-5021 in logs means a dependency did not answer in time (a downstream timeout) [2].  
> - The first action to take is to check the downstream service’s health and its latency [1].  
>
> Please verify these findings in your environment, since the available technical information has medium confidence and should be confirmed against your systems and logs [1][2].
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 13.0 s, 4 model calls, 3,618 tokens

Answer:

> Meaning
> - ERR-5021 corresponds to an HTTP 504 Gateway Timeout error. [1]
>
> Cause
> - It indicates a downstream service (a dependency) did not answer within the gateway timeout window (5 seconds). [1][2]
>
> What to check (ordered)
> 1. Check the health of the downstream service. [1]  
> 2. Check the downstream service latency to see if it is exceeding the 5-second timeout. [1]  
> 3. Inspect logs for entries showing ERR-5021, which indicate a dependency did not answer in time (downstream timeout). [2]
>
> Verification
> - The above findings have medium confidence and should be verified in your environment (service configs, timeout settings, and logs). [1]
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 10.7 s, 3 model calls, 3,044 tokens

Answer:

> ERR-5021 is a 504 Gateway Timeout indicating a downstream service did not answer within 5 seconds [1].  
> In logs this is reported as a gateway timeout meaning a dependency did not answer in time [2].  
> The first action is to check the downstream service’s health and its latency (response times) to identify why it did not reply within the timeout window [1].  
> These findings have medium confidence and should be verified in your environment (for example by reproducing the error and confirming downstream service timings) [1][2].
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 14.2 s, 5 model calls, 4,339 tokens

Answer:

> - ERR-5021 is a 504 Gateway Timeout error. [1]  
> - It means a downstream service did not answer within 5 seconds (i.e., the dependency timed out). [1]  
> - First action: check the downstream service’s health and measure its latency. [1]  
> - Logs that show ERR-5021 indicate a dependency did not answer in time. [2]  
> - These findings have medium confidence and should be verified in your environment (check service health, latency, and full logs to confirm). [1][2]
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.1 s, 5 model calls, 4,014 tokens

Answer:

> ERR-5021 indicates a 504 Gateway Timeout: a downstream service did not answer within 5 seconds [1].  
> Seeing ERR-5021 in the logs means a dependency did not answer in time [2].  
> The first action is to check the downstream service health and its latency [1].  
> These findings have medium confidence and should be verified before taking irreversible actions [1].
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 16.4 s, 5 model calls, 5,163 tokens

Answer:

> ERR-5021 is a 504 Gateway Timeout error. [1]  
> It specifically indicates a downstream service did not answer within 5 seconds. [1]  
> In logs, ERR-5021 (gateway timeout) means a dependency did not answer in time. [2]  
> The first action to take for ERR-5021 is to check the downstream service’s health and its latency. [1]  
> These findings have medium confidence and should be verified in your environment (check logs, monitoring, and service timeouts). [1]
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 16.8 s, 6 model calls, 5,674 tokens

Answer:

> What ERR-5021 means: ERR-5021 maps to an HTTP 504 Gateway Timeout, which indicates a downstream service did not answer within the expected time window [1].  
>
> Cause: ERR-5021 specifically means a downstream dependency did not answer within 5 seconds, i.e., the upstream gateway timed out waiting for the downstream service [1][2].  
>
> Recommended first action: Check the downstream service’s health and measure its latency to see whether it is responding and meeting the 5-second requirement [1].  
>
> Troubleshooting guidance: Treat ERR-5021 as a timeout from a dependency not answering in time and investigate that dependency (health checks, logs, response times, network issues) accordingly [2][1].  
>
> Please verify these findings before taking irreversible action, because the technical findings are rated medium confidence and should be confirmed in your environment [1][2].
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.5 s, 4 model calls, 3,647 tokens

Answer:

> Summary: ERR-5021 is a 504 Gateway Timeout indicating a downstream service did not respond in time [1][2].  
>
> What it means in practice:
> - ERR-5021 specifically corresponds to a 504 Gateway Timeout error [1].  
> - It indicates a downstream service failed to answer within 5 seconds [1].  
> - Logs that show ERR-5021 point to a dependency that did not answer in time [2].  
>
> First steps to take:
> - Check the downstream service health and measure its latency as the first action [1].  
>
> Please verify these findings (they have medium confidence) before taking irreversible actions [1].
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 13.0 s, 4 model calls, 3,712 tokens

Answer:

> Summary — what ERR-5021 means:
> - ERR-5021 corresponds to an HTTP 504 Gateway Timeout error [1].  
> - It indicates a downstream service/dependency did not answer within 5 seconds [1][2].  
> - In logs, ERR-5021 is recorded when a dependency did not answer in time [2].  
>
> Recommended first action:
> - Check the downstream service’s health and measure its latency as the first troubleshooting step [1].  
>
> Verification:
> - These findings are of medium confidence; please verify the above details in your environment or with your service documentation and logs [1][2].
>
> Confidence is medium: please verify the cited sources.

## 3. vague

**Question** (category `vague`):

> how do i know if a new update is safe to keep running?

**Expected:** an answer; routed to technical; cites TECH-DEP-002.

**Why it is in the demo:** the question shares no words with the canary procedure; rewrite and HyDE bridge the vocabulary gap.

**Where it comes from:** eval/labelled/r2.jsonl, vague-technical-01.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 27.3 s, 3 model calls, 6,102 tokens

Answer:

> Summary — what “safe to keep running” means and what to check first
> - Ensure the service meets required compliance registration and data-handling gates before deciding to keep an update running in production; specifically, the service must be registered in the Service Catalog with an owner, on-call rotation and a data classification label [1].  
> - If the service processes personal data, the DPO must screen it and, where required, a DPIA must be approved (CMP-DPIA-001) [1].  
> - Required test evidence before keeping an update includes unit test coverage >= 80% and a passing smoke test in staging [1].  
> - The pipeline run, approver(s) and deployed version must be recorded in an audit trail; both approvals, the commit SHA and deployment time are written to the audit log and changes with fewer than two recorded approvals are reported and rolled back [1][2][3].  
> - Some mandatory checks (checks 1–4) cannot be waived by anyone; exceptions to checks 4–9 require written approval of the Head of Security (valid ≤ 90 days) and a compensating control [4][3].  
>
> Pre-deployment checklist (must be satisfied before promoting beyond canary)
> 1. Service registration and ownership are set in the Service Catalog, and the Service Catalog entry will be updated with the deployed version after deployment [1][5].  
> 2. If personal data is involved, confirm DPO screening and that a DPIA was approved if required [1].  
> 3. Confirm required test evidence: unit test coverage ≥ 80% and passing smoke tests in staging [1].  
> 4. Ensure the pipeline run, approvers, commit SHA and planned deployment time will be recorded in the audit trail per policy [1][2].  
>
> Canary and rollout verification (how to judge the canary/new version)
> - Use a canary: send a small share of production traffic to the new version and let rollctl promote the canary automatically when, for 15 continuous minutes, the error rate (HTTP 5xx) is below 1%, p95 latency is ≤ 20% above the stable version, and no new alert of severity SEV-2 or higher appears [6].  
> - Even for hotfixes, use the canary stage because a failing canary has a small cost compared with deploying a bad hotfix to all pods [7].  
> - During the rollout, watch error rate and p95 latency dashboards for 15 minutes after rollout for immediate detection of degradation [7].  
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version; if anything looks wrong, roll back first and investigate afterwards [5].  
>
> Rollback criteria and steps (when to abort and how to revert)
> - If the canary degrades (fails the automatic promotion criteria), run rollctl rollback <service> --to-previous straight away and discuss afterwards [7].  
> - Manual rollback procedure: run rollctl rollback <service> --to-previous, confirm in the dashboard that traffic is back to the previous version, and open an incident record if customers were affected [8].  
> - Database migrations must be backward compatible for one release so a rollback should never require a database restore [1][8].  
> - A rollback plan must be documented in advance and include the rollctl command and the backward-compatibility statement for DB migrations [1].  
>
> Compliance enforcement and audit posture
> - Auditors sample production changes every quarter and the audit log is retained according to CMP-RET-001; changes found in production without evidence of the compliance gate are rolled back and reported as a policy violation [2][3].  
> - Remember that a change with fewer than two recorded approvals is a policy violation and will be rolled back [2].  
>
> What to do if you need an exception
> - An exception to checks 4–9 requires written Head of Security approval, is valid for at most 90 days, and must include a compensating control [3].  
>
> Verification note
> - The compliance findings and the technical findings are medium confidence; you should verify these requirements and procedures against your current internal policies and tooling before relying on them operationally [compliance: medium confidence][technical: medium confidence].
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 29.5 s, 3 model calls, 7,029 tokens

Answer:

> Summary checklist — steps to decide whether a new update is safe to keep running
>
> 1) Pre-deployment (CI / compliance gate)
> - Ensure the CI compliance gate passed and did not block the release [1].  
> - Confirm the image is built and tagged with the commit SHA (tags like "latest" are rejected) [2].  
> - Verify mandatory CI checks passed: container image scan with no critical vulnerabilities and tracked high findings, dependency scan and licence check (no critical dependency vulnerabilities and no prohibited licences), secrets scan (no credentials in source, images, Helm values or CI variables), and a security review sign-off by a security team member [1].  
> - For new microservices, ensure a security review covering authentication, rate limits, encryption, logging and the data flow diagram was performed (allow ~3 working days) [1].  
> - Confirm unit test, contract test and smoke test ran in the staging namespace and unit test coverage is at least 80% [2][3].  
> - Confirm the image scanner (imgscan) reported no critical vulnerabilities before deployment [2].  
> - Verify the service is registered in the Service Catalog with an owner, an on-call rotation and a data classification label before production [3].  
> - If the service processes personal data, confirm DPO screening and that a DPIA was approved when required [3].  
> - Ensure a documented rollback plan exists specifying use of rollctl rollback <service> --to-previous and that database migrations are backward compatible for one release [3].  
> - Ensure the pipeline run, approver(s), commit SHA and deployment time will be recorded in the audit trail and stored per retention policy (CMP-RET-001) [3][4].  
> - Verify test evidence (unit coverage ≥80% and passing smoke test in staging) is retained for audit [3].  
> - Note: auditors sample production changes quarterly; changes with fewer than two recorded approvals are reported as violations and are rolled back, so confirm approvals are recorded [4].
>
> 2) Staging deployment and automatic safety checks
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back if readiness probes fail [2].  
> - Confirm the smoke test in staging passed before attempting production canary promotion [2][3].
>
> 3) Production canary and automated promotion thresholds
> - Start a canary in production at 5% of traffic for 15 minutes as the first production verification step [2].  
> - Configure automatic promotion such that the canary is promoted only if, for 15 minutes, HTTP 5xx error rate is below 1%, p95 latency is not more than 20% above the stable version, and there are no new alerts of severity SEV-2 or higher [5].  
> - After canary promotion, increase traffic to 25%, 50% and then 100% in steps with a five minute soak time between steps [2].  
> - During rollouts, monitor error rate and p95 latency dashboards for at least 15 minutes after the rollout steps [6].
>
> 4) Rollback criteria and actions
> - If the canary degrades or violates thresholds, run rollctl rollback <service> --to-previous immediately [6][7].  
> - After rollback, confirm in the dashboard that traffic returned to the previous version and open an incident record if customers were affected [7].  
> - Rely on the requirement that database migrations are backward compatible for one release so a rollback does not require a database restore [7].  
> - Use the canary stage even for hotfixes because a failing canary costs minutes but a bad hotfix deployed to every pod can cause major impact [6].
>
> 5) Audit, approvals and retention
> - Ensure both approvals, the commit SHA and the deployment time are written to the audit log [4].  
> - Be aware auditors sample production changes every quarter and will flag changes with fewer than two recorded approvals as violations; ensure audit log retention follows CMP-RET-001 [4].
>
> Verification required
> - The compliance findings and the technical findings are assessed with medium confidence; verify the listed compliance and technical requirements against your organization’s current policies and tooling before relying on them in production (for example, confirm exact approval counts required, retention specifics, and automated promotion implementation). 
>
> If you want, I can produce a condensed pre-deployment checklist or a runbook with the exact commands (e.g., rollctl commands and Helm flags) to use during a rollout.
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 36.5 s, 6 model calls, 12,264 tokens

Answer:

> Recommended checklist to decide whether to keep a new update running in production:
>
> 1) Pre-deploy CI and compliance gates (must pass before production)  
> - Ensure the pipeline built an image tagged with the commit SHA (tags like `latest` are rejected) and that unit tests, contract tests and a staging smoke test ran with at least 80% unit test coverage recorded by the pipeline [1][1].  
> - Confirm the image was scanned by imgscan with no critical vulnerabilities and that dependency/license scans report no critical vulnerabilities and no prohibited licences [1][2].  
> - Confirm a secrets scan found no credentials in code/images/Helm/CI variables and that a security team member has signed off on the security review (for new microservices that review must cover authentication, rate limits, encryption, logging and a data flow diagram) [2].  
> - Verify service registration in the Service Catalog with owner, on-call rotation and data classification label; privacy screening by the DPO and DPIA approval when required for personal data; an audit trail recording the pipeline run, approver and deployed version; test evidence; and a documented rollback plan with rollctl usage and one-release backward-compatible DB migrations are all present before production [3].  
> - Ensure there are two recorded approvals in the repository: one from a code owner and a second reviewer who is not the author and not the first approver; approvals in chat or e-mail do not count and the pipeline refuses to start production without these approvals [4][5].  
> - Maintain reviewer behavior: reviewers must read the whole change and run it where risk requires it; approving without reading is a violation; authors should request review early and explain risk; and service owners must keep the code-owner file current so at least three people can act as second reviewer [6].  
>
> 2) Staging deployment and verification  
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail, and ensure the staging smoke tests passed in the pipeline [1].  
>
> 3) Canary/initial production verification  
> - Start a canary that sends ~5% of production traffic to the new version for 15 minutes as the first production verification step [1][7].  
> - Promote the canary automatically only when, for 15 minutes, HTTP 5xx error rate is below 1%, p95 latency is not more than 20% above the stable version, and there are no new alerts of severity SEV-2 or higher [7].  
>
> 4) Rollout strategy after successful canary  
> - After a successful canary, perform a staged rollout increasing traffic to 25%, 50% and then 100% with five minute soak times between steps [1].  
> - Keep the previous version deployed (scaled to zero) for 24 hours after a full rollout so a rollback can be performed in under two minutes [8].  
>
> 5) Monitoring and immediate rollback criteria  
> - During rollout and after promotion, watch error rate and p95 latency dashboards for at least 15 minutes after each step [9].  
> - If the canary degrades (or rollout metrics breach the criteria), run rollctl rollback <service> --to-previous straight away and confirm in the dashboard that traffic returned to the previous version; open an incident record if customers were affected [9][10].  
>
> 6) Audit, retention and post-release checks  
> - Ensure the commit SHA, deployment time and both approvals are recorded in the audit log and retained per the audit-retention policy referenced (auditors sample production changes quarterly and report changes with fewer than two recorded approvals as policy violations that are rolled back) [5].  
> - Retain test evidence (including >=80% unit test coverage and staging smoke test results) and the documented rollback plan alongside the pipeline audit trail [3][5].  
>
> Important operational reminders  
> - Even for hotfixes, use the canary stage because a failing canary costs minutes while a bad hotfix rolled to every pod is far worse [9].  
> - If the canary succeeds, still continue to monitor for the specified windows and metrics during the staged rollout steps [1][9].  
>
> Verification required  
> - The compliance-related findings above have medium confidence and should be verified with your compliance team or the authoritative compliance documentation before relying on them for a production decision.
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 32.4 s, 4 model calls, 10,522 tokens

Answer:

> Summary checklist — steps to determine whether a new update is safe to keep running in production:
>
> 1. CI/CD and artifact controls
> - Ensure the pipeline built an image tagged with the commit SHA (tags like `latest` are rejected). [1]  
> - Confirm the image scanner reported no critical vulnerabilities. [1]  
> - Verify dependency and license scans show no critical vulnerabilities and no prohibited licences. [2]
>
> 2. Automated tests and staging verification
> - Confirm unit tests, contract tests and a staging smoke test have run and passed, with unit test coverage at least 80%. [1][3]  
> - Deploy to staging with Helm using --atomic so the release rolls back automatically on readiness probe failure. [1]  
>
> 3. Security, privacy and service registration checks (mandatory before production)
> - Confirm the secrets scanner found no credentials in source, images, Helm values or CI variables. [2]  
> - Obtain a security team sign-off; for new microservices this must cover authentication, rate limits, encryption, logging and the data-flow diagram. [2]  
> - Ensure the service is registered in the Service Catalog with an owner, on-call rotation and data classification label. [3]  
> - If personal data is processed, confirm privacy screening by the DPO and DPIA approval. [3]  
> - Remember checks in items above (image scan, dependency/license scan, secrets scan, security review) cannot be waived. [2][4]
>
> 4. Approvals and audit trail
> - Confirm two recorded approvals in the repository: one from a code owner and a second reviewer who is not the author and not the first approver; approvals in chat or e-mail do not count and the pipeline will refuse to start production without both. [5]  
> - Verify the pipeline recorded the commit SHA, deployment time and both approvers in the audit log (the audit log is retained per CMP-RET-001). [6]  
> - Ensure reviewers read the whole change and run it where risk requires; authors should have requested review early and service owners must keep code-owner files current so at least three people can act as second reviewer. [7]
>
> 5. Production rollout strategy and monitoring
> - Always use a canary in production: start with 5% of traffic for 15 minutes. [1][8]  
> - Monitor the canary for 15 minutes watching error rate (HTTP 5xx), p95 latency and alerts; the canary success criteria are: error rate below 1%, p95 latency no more than 20% above the stable version, and no new alert of severity SEV-2 or higher. [8]  
> - If the canary is healthy for 15 minutes, allow automatic promotion by rollctl; otherwise run rollctl rollback <service> --to-previous immediately and discuss afterwards. [1][8][9][10]  
> - After canary success, increase traffic in steps to 25%, 50% and 100% with a five-minute soak between steps, monitoring the same metrics. [1]  
> - During rollout, if the canary degrades, perform immediate rollback with rollctl and confirm traffic has returned to the previous version in the dashboard; open an incident if customers were affected. [8][10]
>
> 6. Rollback and migration safety
> - Keep the previous version deployed (scaled to zero) for 24 hours after a full rollout so rollback takes under two minutes. [11]  
> - Ensure database migrations are backward compatible for one release so a rollback does not require a DB restore. [10]
>
> 7. Post-deployment records and audit
> - Record the pipeline run, approver and deployed version in the audit trail and retain change records per the retention policy. [3][6]  
> - Be aware auditors sample production changes quarterly and may report or roll back changes with fewer than two recorded approvals. [6]
>
> Verification note
> - The compliance findings above have medium confidence and should be verified against the authoritative policies and retention spec (CMP-RET-001) before relying on them. [2][4][6]
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 29.9 s, 6 model calls, 12,674 tokens

Answer:

> Below are the practical, ordered checks and actions to decide whether a new update is safe to keep running in production.
>
> Pre-release (gates that must pass before deploying)
> 1. Ensure the CI compliance gate passes; it blocks the release on failure and cannot be waived for the mandatory checks 1–4 [1][2].  
> 2. Confirm container image scan (imgscan) reports no critical vulnerabilities and that any high findings have tracked tickets [1].  
> 3. Confirm dependency scan and licence checks report no critical dependency vulnerabilities and no prohibited licences [1].  
> 4. Confirm a secrets scan finds no credentials [1].  
> 5. Obtain a security review sign-off by a security team member; for new microservices the review must cover authentication, rate limits, encryption, logging and the data flow diagram [1].  
> 6. Ensure required automated tests passed: unit tests (>= 80% coverage), contract tests, and a passing smoke test in staging [3][4].  
> 7. Verify the CI pipeline built images tagged with the commit SHA (not `latest`) [4].  
> 8. Record two repository approvals for the change: one from a code owner and a second reviewer who is not the author and not the first approver; approvals via chat or email do not count and the author can never be one of the two approvers [5].  
> 9. An audit trail must record the pipeline run, the approver(s), the commit SHA, the deployed version and the deployment time, and this audit log is retained per CMP-RET-001 [3][6].  
> 10. Ensure mandatory post-gate items are in place before final production enablement: service catalog registration with an owner, an on-call rotation, and a data classification label [3].  
> 11. If the service processes personal data, the DPO must screen it and a DPIA must be approved where required [3].  
> 12. Document a rollback plan showing how to run `rollctl rollback <service> --to-previous` and state that DB migrations are backward compatible for one release [3][7].
>
> Staging and deployment strategy
> 13. Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [4].  
> 14. Run the smoke test in staging and validate metrics/dashboards before promoting to production [4].  
>
> Canary and progressive rollout criteria
> 15. Use the canary rollout: send 5% of production traffic for 15 minutes as part of the pipeline [4].  
> 16. The canary is promoted automatically when, for 15 minutes, the error rate (HTTP 5xx) is below 1%, p95 latency is not more than 20% above the stable version, and no new alert of severity SEV-2 or higher appears [8].  
> 17. For full rollout increase traffic in steps to 25%, 50% and 100% with a five-minute soak between steps, and watch error rate and p95 latency dashboards for 15 minutes after the rollout [4][9].  
>
> Monitoring, detection and rollback criteria
> 18. During canary and rollout monitor the error rate and p95 latency dashboards and watch for new SEV-2+ alerts [9][8].  
> 19. If the canary degrades (violates the error-rate, latency or alert criteria), run `rollctl rollback <service> --to-previous` immediately [9][7].  
> 20. Manual rollback steps: run `rollctl rollback <service> --to-previous`, confirm in the dashboard that traffic is back on the previous version, and open an incident record if customers were affected [7].  
> 21. Database migrations must be backward compatible for one release so rollbacks do not require DB restores [7].  
> 22. The previous version remains available (scaled to zero) for 24 hours after a full rollout to enable rollback in under two minutes [10].  
>
> Post-deployment compliance and audit
> 23. Keep the audit log of approvals, commit SHA and deployment time as required; auditors sample production changes quarterly and will report and roll back any change with fewer than two recorded approvals [6].  
>
> Verification recommendation
> 24. The compliance and technical findings above are provided with medium confidence and should be verified against your current internal policies and pipeline configuration before relying on them for a production decision [compliance findings medium confidence][technical findings medium confidence].  
>
> Parts not covered by the findings
> - None (all requested items had findings).
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour fail, documents pass, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** Number of required approvers for a production change (policy conflict, escalated, winner SEC-POL-009; other side SEC-POL-001)
- **Escalated to a person:** yes
- **Cost of the run:** 42.4 s, 8 model calls, 15,083 tokens

Answer:

> Below is a concise, actionable checklist you can follow to decide whether a new update is safe to keep running in production.
>
> Pre-deploy (CI / build / compliance)
> - Ensure CI built the image and tagged it with the commit SHA (tags such as "latest" are rejected). [1]  
> - Verify unit tests, contract tests and a smoke test ran in staging and unit test coverage is at least 80%. [1][2]  
> - Confirm the image scanner (imgscan) reports no critical vulnerabilities and the CI compliance gate reported no critical vulnerabilities; any high findings must have an open ticket with a due date. [1][3]  
> - Confirm dependency scans and licence checks in the CI compliance gate found no critical dependency vulnerabilities and no prohibited licences (e.g., strong copyleft) for distributed code. [3]  
> - Confirm the secrets check in CI found no credentials in source, images, Helm values or CI variables. [3]  
> - For a new microservice, ensure a security review sign-off by security (covering auth, rate limits, encryption, logging and the data flow diagram); plan ~3 working days for the review. [3]  
> - Register the service in the Service Catalog with an owner, an on-call rotation and a data classification label. [2]  
> - If the service processes personal data, ensure the DPO screened it and, where required, an approved DPIA exists. [2]  
> - For a new microservice or any change to a Tier 1 service, submit a Normal change to the CAB and attach the compliance gate evidence. [4]  
> - Record the pipeline run, approver(s) and deployed version in the audit trail as required. [2][5]  
> - Keep test evidence and deployment records per the retention policy (audit evidence retention CMP-RET-001). [5]  
> - Prepare a rollback plan that documents use of rollctl rollback <service> --to-previous and states that database migrations are backward compatible for one release. [2]
>
> Canary and rollout verification (production)
> - Deploy to staging with Helm upgrade --atomic so the release rolls back automatically if readiness probes fail. [1]  
> - Use a canary in production that sends 5% of traffic to the new version for 15 minutes. [1]  
> - Let rollctl promote the canary automatically only if, for the 15-minute canary window, error rate (HTTP 5xx) is below 1%, p95 latency is not more than 20% above the stable version, and no new alerts of severity SEV-2 or higher occurred. [6]  
> - If the canary fails or degrades, run rollctl rollback <service> --to-previous immediately. [7]  
> - After canary success, perform a staged full rollout increasing traffic to 25%, 50% and 100% with five-minute soak times between steps. [1]  
> - During rollout and for 15 minutes after each step, watch error rate and p95 latency dashboards closely. [1][7]  
> - After full deployment, check the service dashboard for error rate and p95 latency for 30 minutes; if anything looks wrong, roll back first and investigate afterwards. [8]  
> - Use the canary stage even for hotfixes since a failing canary is faster to detect than rolling a bad hotfix to all pods. [7]
>
> Rollback and incident handling
> - If you need to rollback, run rollctl rollback <service> --to-previous and confirm dashboards show traffic back on the previous version. [9]  
> - Open an incident record if customers were affected. [9]  
> - Ensure database migrations are backward compatible for one release so a rollback does not require restoring the database. [2][9]
>
> Audit and approvals
> - Ensure both approvals, the commit SHA and the deployment time are written to the audit log; auditors sample production changes quarterly and a change with fewer than two recorded approvals is reported as a policy violation and rolled back (this source is preferred). [5]  
> - An alternate finding records pipeline run, approver and deployed version in the audit trail (this other source says only one approver is recorded). [2]
>
> Verification and confidence
> - The compliance findings have medium confidence and should be verified against your authoritative internal compliance documentation before relying on them operationally. [compliance: medium confidence][3][2][4]
>
> If any required CI/compliance check, canary threshold, or monitoring check fails at any stage, roll back immediately and follow the incident and postmortem process above. [6][7][8][9]
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-OBS-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 41.9 s, 8 model calls, 19,106 tokens

Answer:

> Below are concrete steps to decide whether a new update is safe to keep running in production, combining the mandatory compliance checks, the CI/CD/testing gates, the canary and rollout criteria, monitoring and rollback rules, and the audit/recording requirements you must meet. Verify the findings below, as the compliance and technical findings have medium confidence and should be confirmed for your environment [1][2].
>
> Before deployment — CI and compliance gates
> - The CI pipeline must build an image tagged with the commit SHA (tags such as "latest" are rejected) and run unit, contract and a smoke test in staging; unit test coverage must be at least 80% [2].  
> - The compliance gate in the CI pipeline is mandatory and a failed gate blocks the release [1].  
> - Mandatory compliance checks that must pass before production include container image scan (no critical vulnerabilities; high findings must have an associated ticket with a due date), dependency scan and licence check (no critical dependency vulnerabilities and no prohibited licences), and secrets scanning (no credentials in source, images, Helm values or CI variables) [1].  
> - The image scanner (imgscan) must report no critical vulnerabilities prior to deployment [2][1].  
> - The compliance gate also requires a security review sign-off by a member of the security team; for a new microservice this review covers authentication, rate limits, encryption, logging and a data flow diagram and is planned for 3 working days [1].  
> - Service registration in the Service Catalog with an owner, on-call rotation and a data classification label is mandatory before production, and if the service processes personal data the DPO must screen it and where required a DPIA must be approved [3].  
> - Test evidence required includes at least 80% unit test coverage and a passing smoke test in staging [3][2].  
> - A documented rollback plan is required, including use of rollctl rollback <service> --to-previous and a statement that database migrations are backward compatible for one release [3].
>
> Approvals and audit trail (must be satisfied before production stage runs)
> - Every change to production requires two approvals: one from a code owner of the service and a second reviewer who is not the author and not the first approver; the author can never count as one of the two approvers [4].  
> - Approvals must be recorded in the repository (chat or e-mail approvals do not count) and the pipeline will refuse to start the production stage when one approval is missing [4].  
> - Both approvals, the commit SHA and the deployment time are written to the audit log and the deployment audit trail produced by the CI pipeline must record who started the run, the commit SHA, the approvers, the compliance gate results and the deployed version [5][6].  
> - Auditors sample production changes quarterly; a change with fewer than two recorded approvals is reported as a policy violation and the change is rolled back [5].
>
> Staging deployment and pre-production safety
> - Deploy to staging uses Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [2].  
> - Ensure staging smoke tests pass and review the staging service dashboard and metrics before proceeding to production [2][7].
>
> Canary and automated promotion/rollback criteria
> - The canary configuration sends a small share of production traffic to the new version; the pipeline specifies 5% for 15 minutes [2][8].  
> - rollctl will promote the canary automatically when, for 15 minutes, HTTP 5xx error rate is below 1%, p95 latency is no more than 20% above the stable version, and there are no new alerts of severity SEV-2 or higher [8].  
> - rollctl will automatically roll back the canary when the error rate exceeds 2% or when the readiness probe fails on more than 30% of canary pods [9].  
> - After canary promotion, full rollout increases traffic in steps to 25%, 50% and 100% with a five minute soak time between steps [2].
>
> Monitoring and manual verification during and after rollout
> - Each service exposes /metrics in Prometheus format and mandatory metrics to monitor are request rate, error rate, latency histogram and saturation (CPU, memory, pool usage) [10].  
> - After the deployment you must check the service dashboard for error rate and p95 latency for 30 minutes, update the Service Catalog entry with the deployed version, and if anything looks wrong you must roll back first and investigate afterwards [7].  
> - The deployment decision process should use the named tools and practices: CI build/tagging, unit/contract/smoke tests, imgscan, Helm --atomic, rollctl, Prometheus metrics and service dashboards [2][8][9][10][7].
>
> Rollback and recovery
> - Keep the documented rollback plan ready and be prepared to run rollctl rollback <service> --to-previous if your checks or monitoring indicate a problem [3].  
> - Remember that database migrations must be backward compatible for one release per the documented requirement [3].
>
> What gets recorded and why it matters
> - Approvals, the commit SHA and deployment time are written to the audit log and the pipeline’s deployment audit trail must record who started the run, the commit SHA, the approvers, the compliance gate results and the deployed version; auditors sample production changes quarterly and will report/roll back any change missing required approvals [5][6][4].
>
> Verification required
> - The compliance findings above have medium confidence and should be verified in your organisation’s policy sources [1][3][4][5][6].  
> - The technical findings above have medium confidence and should be verified against your CI/CD and runbook documentation and tool configurations [2][8][9][10][7].
>
> If you want, I can turn this into a checklist you can follow for each release (pre-deploy checks, approvals snapshot, staging checklist, canary checklist, monitoring checklist, rollback actions).
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour fail, documents pass, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** Number of required approvals for production changes (policy conflict, escalated, winner SEC-POL-009; other side SEC-POL-001)
- **Escalated to a person:** yes
- **Cost of the run:** 40.6 s, 8 model calls, 18,580 tokens

Answer:

> Summary checklist — how to decide whether to keep a new update running
>
> 1) Verify required compliance gates and evidence before production deploy
> - The release must pass the compliance gate in CI; if it fails the gate the release is blocked [1].  
> - The compliance gate must include: container image scan (imgscan) with no critical vulnerabilities and tracked high findings; dependency scan and licence check with no critical vulnerabilities and no prohibited licences; secrets check with no credentials found; and a security review sign-off covering authentication, rate limits, encryption, logging and the data flow diagram (security review plans 3 working days) [1].  
> - Additional mandatory checks: service registered in the Service Catalog with an owner, on-call rotation and data classification label; privacy screening by the DPO when personal data is processed and a DPIA where required; an audit trail recording the pipeline run, approver and deployed version; unit test coverage >=80% and a passing staging smoke test; and a documented rollback plan including rollctl rollback usage and DB migrations backward-compatible for one release [2].  
> - Every production change needs two approvals before the pipeline may deploy it: approval of a code owner of the service and approval of a second reviewer who is not the author and not the first approver; the author cannot count as an approver [3][4].  
> - Approvals must be recorded in the repository — approvals given in chat or e-mail do not count and the pipeline refuses to start the production stage when an approval is missing [3].  
> - Both approvals, the commit SHA and the deployment time are written to the audit log, and auditors sample production changes every quarter; a change with fewer than two recorded approvals is reported as a policy violation and the change is rolled back [4].  
> - The pipeline enforces one approving code-owner review and production deployment credentials belong to the pipeline, not to engineers (this statement differs from the two-approval rule above) [5].  
>
> 2) (Important) Conflicting requirement and verification advice
> - The effective policy to require two approvals is supported by [3][4]; another finding says the pipeline enforces one approving code-owner review [5]. You should verify which rule is active in your environment before relying on either version [3][4][5].  
> - The compliance findings are medium confidence; please verify them against your current organizational policy and the live CI/CD configuration [1][2][3][4][5].
>
> 3) Confirm CI/CD and test-stage technical checks
> - The CI pipeline must build the image and tag it with the commit SHA (tags such as 'latest' are rejected) [6].  
> - The Test stage runs unit tests, contract tests and a smoke test in the 'staging' namespace and requires minimum unit test coverage of 80% [6].  
> - The image scanner 'imgscan' must report no critical vulnerabilities during the Scan stage [6].  
> - Deploy to staging uses 'helm upgrade --atomic' and will automatically roll back if readiness probes fail [6].  
> - These technical findings are medium confidence and should be verified against your current CI/CD implementation [6].
>
> 4) Use the provided canary and rollout strategy and promotion criteria
> - Start production verification with a canary that receives 5% of traffic for 15 minutes as the first production verification step [6].  
> - The canary is promoted automatically (after 15 minutes) only if error rate (HTTP 5xx) is below 1%, p95 latency is not more than 20% above the stable version, and there are no new alerts of severity SEV-2 or higher [7].  
> - If promoted, full rollout increases traffic to 25%, then 50%, then 100% in steps, with a five-minute soak time between steps [6].  
> - rollctl will automatically roll back a canary when the error rate exceeds 2% [8].  
> - rollctl will also automatically roll back when the readiness probe fails on more than 30% of canary pods [8].  
> - Monitor error rate and p95 latency dashboards for 15 minutes during the rollout and, if the canary degrades, run: rollctl rollback <service> --to-previous immediately and discuss the cause afterwards [9].  
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes; if anything looks wrong, roll back first and investigate afterwards [10].  
> - These technical rollout and rollback behaviors are medium confidence and should be verified against your runtime and tooling [6][7][8][9][10].
>
> 5) Audit trail and retention
> - The approvals, commit SHA and deployment time are written to the audit log (CMP-AUD-001) and the audit log is retained as described in CMP-RET-001 [4].  
>
> Quick practical decision rule (when you see a new update deployed)
> - Are all compliance gate checks present and green and approvals recorded in-repo? If not, do not keep the update running and remediate [1][2][3][4].  
> - Did CI build and tag with the commit SHA, pass unit/test/smoke with >=80% coverage, and imgscan report no critical vulns? If not, do not keep it running [6].  
> - During canary: has 15 minutes elapsed with error rate <1%, p95 <= +20% of stable, and no SEV-2+ alerts? If yes, promote; if error rate >2% or readiness probe failures exceed thresholds, rollctl should roll back automatically and you should run rollctl rollback if needed [7][8][9].  
> - After full deployment: monitor for 30 minutes; if error rate or p95 degrades, roll back immediately and investigate [10].
>
> Verification required
> - The compliance rules and technical rollout settings above are of medium confidence; verify them against your live CI/CD, service catalog, and compliance documentation before relying on them operationally [1][2][3][4][5][6][7][8][9][10].
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 43.5 s, 6 model calls, 13,171 tokens

Answer:

> Below are the practical steps to decide whether a new update is safe to keep running, with the checks, rollout/monitoring actions, and rollback criteria you must follow.
>
> Pre-release mandatory compliance checks and evidence
> - Ensure the CI compliance gate passes; a failed gate blocks the release. [1]  
> - Run and pass checks 1–4: container image scan, dependency/license check, secrets check, and a security review sign-off; these are mandatory and may not be waived. [1][2]  
> - Require the container image scan to report no critical vulnerabilities, and create a ticket with a due date for any high findings. [1]  
> - Require the dependency scan to show no critical dependency vulnerabilities and no prohibited licences (strong copyleft for distributed code). [1]  
> - Ensure the secrets scanner finds no credentials in source, images, Helm values or CI variables. [1]  
> - Obtain a security review sign-off from a security team member in the portal; for a new microservice this review covers authentication, rate limits, encryption, logging and the data flow diagram and should be planned for three working days. [1]  
> - Register the service in the Service Catalog with an owner, on-call rotation and data classification label; perform privacy screening by the DPO and a DPIA where required. [3]  
> - Record the pipeline run, approver and deployed version in the audit trail; retain unit test coverage >=80% and a passing smoke test in staging; and have a documented rollback plan (use rollctl and ensure DB migrations are backward compatible for one release). [3]  
> - Require two approvals recorded in the repository: one from a code owner and a second reviewer who is not the author and not the first approver; approvals via chat or email do not count. [4]  
> - Ensure reviewers read the whole change and run it where risk requires it; service owners must keep the code-owner file current and ensure at least three people can act as the second reviewer. [5]  
> - Both approvals, the commit SHA and the deployment time must be written to the audit log; auditors sample production changes quarterly and changes with fewer than two recorded approvals are reported and rolled back. [6]  
> - Note: the audit log retention policy is referenced (CMP-RET-001) but the retention details are not included in these findings and should be checked in that policy. [6]
>
> CI / staging verification
> - The CI pipeline must build an image, tag it with the commit SHA (not using tags like "latest"), and run unit tests, contract tests and a smoke test in the staging namespace with minimum unit test coverage of 80%. [7]  
> - The image scanner (imgscan) must report no critical vulnerabilities in the Scan stage. [7]  
> - Deploy to staging using Helm upgrade with --atomic so the release rolls back automatically if readiness probes fail. [7]
>
> Canary and gradual rollout with metrics to monitor
> - Use the pipeline’s canary stage: start with 5% of production traffic for 15 minutes as the initial canary. [7]  
> - The canary is promoted automatically by rollctl when, over 15 minutes, HTTP 5xx error rate is below 1%, p95 latency is not more than 20% above the stable version, and there is no new alert of severity SEV-2 or higher. [8]  
> - After promotion, increase traffic in steps to 25%, 50% and 100% with five-minute soak times between steps. [7]  
> - During and after rollout watch the error rate and p95 latency dashboards for at least 15 minutes following the rollout. [9]
>
> Rollback criteria and procedure
> - If the canary degrades (violating the error-rate, latency, or alert conditions) run rollctl rollback <service> --to-previous straight away. [9]  
> - To perform a manual rollback run rollctl rollback <service> --to-previous, confirm in the dashboard that traffic is back on the previous version, and open an incident record if customers were affected. [10]  
> - Ensure database migrations are backward compatible for one release so rollbacks do not require a DB restore. [10]  
> - The previous version is retained (scaled to zero) for 24 hours after a full rollout so a rollback should take under two minutes. [11]
>
> Operational controls and monitoring to confirm safety
> - During rollout and after promotion, continuously monitor HTTP 5xx error rates, p95 latency, and alerting for SEV-2 or higher as the primary indicators for whether the update is safe to keep running. [8][9]  
> - Keep the rollback plan, approvals, commit SHA and deployment time recorded and available for audits and incident review. [3][6]
>
> Verification and next actions
> - Treat the compliance and technical findings above as medium confidence and verify them against your organisation’s authoritative policies and TECH-DEP-002 and CMP-RET-001 documents before relying on them. [1][7][6]
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (1.00), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 40.9 s, 6 model calls, 13,423 tokens

Answer:

> Below are the practical steps and checks you should use to decide whether a new update is safe to keep running in production.
>
> Pre-deployment (mandatory compliance + CI checks)
> - Require the change to pass the compliance gate stage of the CI pipeline, which blocks release on failure and includes a container image scan, dependency & licence check, secret scanner, and a security review sign-off [1][2].  
> - Ensure the container image scan reports no critical vulnerabilities; any high findings must have an open ticket with a due date (SEC-POL-005) [2].  
> - Ensure the dependency scan reports no critical dependency vulnerabilities and no licences from the prohibited list (strong copyleft licences in distributed code) [2].  
> - Ensure the secrets scanner finds no credentials in source code, images, Helm values or CI variables (SEC-POL-002) [2].  
> - Obtain a security team member sign-off in the portal; for a new microservice that review covers authentication, rate limits, encryption, logging and the data flow diagram and is planned for 3 working days [2].  
> - Confirm the service is registered in the Service Catalog with an owner, an on-call rotation and a data classification label (SEC-POL-007) [3].  
> - If the service processes personal data, have the DPO screen it and, where required, get a DPIA approved (CMP-DPIA-001) [3].  
> - Provide required test evidence: unit test coverage of at least 80% and a passing smoke test in staging [3].  
> - Record a rollback plan that documents use of rollctl rollback <service> --to-previous and states database migrations are backward compatible for one release (so a rollback does not require a DB restore) (TECH-DEP-002) [3][4].  
> - Obtain two approvals recorded in the repository: one from a code owner and a second reviewer who is not the author and not the first approver; the pipeline will refuse to start production when one is missing [5].  
> - Do not use chat or e-mail approvals (they do not count); the author can never be one of the two approvers [5].  
> - Verify the pipeline run, the approver and the deployed version will be recorded in the audit trail [3].
>
> Deployment and verification procedure
> - Build the image in CI and tag it with the commit SHA (tags such as latest are rejected) [6].  
> - Run the Test stage including unit tests, contract tests and a smoke test in the staging namespace, meeting the minimum 80% unit-test coverage requirement [6].  
> - Require the image scanner (imgscan) to report no critical vulnerabilities before deployment [6].  
> - Deploy to staging using Helm upgrade with --atomic so the release is rolled back automatically if readiness probes fail [6].  
> - Start production rollout with a canary that sends 5% of production traffic for 15 minutes as the first verification stage [6].  
> - Promote the canary automatically (using rollctl) only when, for 15 minutes, the error rate (HTTP 5xx) is below 1 percent, p95 latency is not more than 20% above the stable version, and no new alert of severity SEV-2 or higher has fired [7].  
> - If canary promotion succeeds, perform stepped full rollout increasing traffic to 25%, 50% and 100% with a five-minute soak time between steps [6].  
> - During the rollout, actively watch the error rate and p95 latency dashboards for at least 15 minutes after the rollout [8].  
>
> Rollback criteria and actions
> - If the canary degrades (fails the criteria above), run rollctl rollback <service> --to-previous immediately [8].  
> - Manual rollback procedure is to run rollctl rollback <service> --to-previous, confirm in the dashboard that traffic is back on the previous version, and open an incident if customers were affected [4].  
> - Rely on database migrations being backward compatible for one release so that rollbacks do not require a database restore [4].  
> - The previous version remains available (scaled to zero) for 24 hours after a full rollout so a rollback can be completed in under two minutes [9].
>
> Operational and audit considerations
> - Keep the pipeline run, approver identity, and deployed version recorded in the audit trail for retention and future review [3].  
>
> Verification note
> - The compliance findings above have medium confidence and should be verified before you rely on them as authoritative [1][2][3][5].  
> - The technical findings above have medium confidence and should be verified before you rely on them as authoritative [6][7][8][4][9].
>
> Confidence is medium: please verify the cited sources.

## 4. cross-domain-rule

**Question** (category `cross_domain_rule`):

> How do I get temporary read access to the production database to debug an issue?

**Expected:** an answer; routed to technical, compliance; cites SEC-POL-004.

**Why it is in the demo:** sounds technical, but the access rule lives in compliance; the router must add that domain.

**Where it comes from:** data/probes/routing.yaml, rule-prod-data-access.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.83), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-DATA-001, BIZ-OWN-001, CMP-RET-002, SEC-POL-001, SEC-POL-004, SEC-POL-009, TECH-DB-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 27.3 s, 4 model calls, 8,105 tokens

Answer:

> Summary of required approvals and limits
> - You must request a just-in-time elevated production access using a ticket or incident id; that request must be approved by the service owner for the affected service/workflow/dataset [1].  
> - Elevated database read access is limited to a maximum of 4 hours and is automatically revoked after that period [1].  
> - If the data you need is classified as Restricted, you also need the data owner’s written approval and access is limited to named people only [1].  
> - Approvals and related activity are recorded in the audit log (CMP-AUD-001) and retained according to the audit retention policy (CMP-RET-001) [2].  
> - Only support agents, their team lead, and the DPO may read the content of a support ticket; any other person’s access to ticket content requires its own ticket and is recorded in the audit log [2].  
> - Exceptions to access controls require written approval of the Head of Security, are valid for at most 90 days, and require a compensating control; changes/accesses without evidence of the required gate are treated as violations [3].  
>
> Concrete technical approach to debug with read-only access
> - Prefer running reporting and investigative queries against the read replica rather than the primary production database where possible [4].  
> - To identify slow queries, open the database dashboard and sort queries by total time, then run EXPLAIN (ANALYZE, BUFFERS) on the worst queries [5].  
> - To check for long-running transactions on PostgreSQL, run: SELECT pid, now() - xact_start FROM pg_stat_activity WHERE state <> 'idle' [5].  
> - If database CPU remains above 80% for 10 minutes while you are debugging, page the database on-call engineer per the runbook [6].  
>
> Operational steps you should follow (order of actions)
> 1. Confirm the service/workflow/dataset owner from the Service Catalog (owners are recorded as named teams) [7].  
> 2. Open a just-in-time elevated-access request including a ticket or incident id, stating the business justification and the queries you intend to run [1][2].  
> 3. Obtain approval from the service owner; if the data is Restricted, obtain written approval from the data owner and ensure your name is listed if required [1].  
> 4. Use read-replica access for reporting/diagnostics when possible and run the recommended diagnostics (dashboard → sort by total time; EXPLAIN ANALYZE on worst queries; check pg_stat_activity for long transactions) [4][5].  
> 5. Ensure the access duration does not exceed 4 hours; expect automatic revocation at or before that limit [1].  
> 6. Record all approvals and the incident/ticket id so the activity is captured in the audit log (CMP-AUD-001) and retained per policy (CMP-RET-001) [2].  
> 7. If you need an exception (longer access or different controls), obtain written Head of Security approval and implement compensating controls; be aware exceptions expire in ≤90 days [3].  
>
> Evidence and audit items to include in your request/ticket
> - Ticket/incident id and explicit business justification for the access [1][2].  
> - Name of the requesting person(s) and the service owner approval; for Restricted data include the data owner’s written approval and named persons list [1][2].  
> - Any commands/queries you intend to run and the start/end times so auditors can correlate actions with logs and approvals [8][2].  
>
> Limitations and items to verify
> - The service ownership model, DPO/Head of Security responsibilities, and the timing for DPO DPIA screening are described but you should verify these business-process details before acting because the business findings have medium confidence [7][9][10].  
> - The mandatory controls above (just-in-time ticket, 4-hour cap, data-owner requirements, audit logging) should be verified because the compliance findings have medium confidence [1][2][8][3].  
> - The recommended technical steps (use read-replica, query diagnostics commands, paging thresholds) are from the runbook and should be verified before execution because the technical findings have medium confidence [4][5][6].  
>
> Missing information you should obtain before requesting access
> - The provided findings do not describe which ticketing system or exact workflow to use, any SLA for approval, or the escalation path for temporary access requests; obtain those specifics from your team or platform owner before proceeding [business: not available].  
>
> If you want, I can draft the exact ticket text (justification, required fields, and the queries you plan to run) that matches the required evidence items above.
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.83), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-DATA-001, CMP-AUD-001, CMP-RET-002, SEC-POL-004, SEC-POL-009
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** yes
- **Cost of the run:** 27.5 s, 4 model calls, 8,104 tokens

Answer:

> Steps to request temporary read access to production for debugging
>
> 1) Open a just-in-time elevated-access request tied to a ticket or incident ID. [1]  
> 2) Get approval from the service owner for that just-in-time elevated access. [1]  
> 3) If the data you need contains Restricted data, obtain written approval from the data owner and ensure the request names the specific people who will receive access. [1]  
> 4) Keep the requested access time within the allowed maximum of 4 hours; the access will be automatically revoked after that period. [1]  
> 5) In the request justify the purpose, minimal data required, and retention — and involve the business owner for sign-off on legitimacy, minimal data use, and acceptable retention (business-owner sign-off target SLA: 3 working days). [2]  
> 6) Expect privacy screening by the DPO (which may require a DPIA); DPO screening SLA is 5 working days and a full DPIA has a 10-working-day SLA. [3]  
> 7) Expect a security review covering access controls, encryption and logging; if the data is Restricted, Head of Security sign-off is additionally required. [3]  
> 8) Record evidence required by the Production Change Approval standard: both approvals, the commit SHA and the deployment time must be written to the audit log. [4]  
> 9) Understand that audit logs are written to a separate append-only store that engineers can read but cannot edit or delete, and that audit clocks are synchronised so cross-system records can be ordered and gaps generate alerts to security within 15 minutes. [5]  
> 10) Be aware access to the audit store is restricted to Security, Internal Audit and the DPO, and every query of the audit store is itself audited. [5]  
> 11) If you need to involve support, note support-ticket contents are readable only by support agents, their team lead and the DPO; any other access requires its own ticket and will be recorded in the audit log. [5][6]  
> 12) If exporting support records, only masked samples may leave the support tool per policy. [6]
>
> Additional organizational/workflow items to follow or expect
> - New data-processing workflows must go through an Intake step (BIZ-INTAKE-001) where requests flagged as “data processing” are accepted by the Portfolio Board. [2]  
> - The workflow owner must file a Data Processing Request (DPR) in the portal including purpose, data categories, classification, systems, recipients, retention and fields marked pii: true in workflow.yaml. [2]  
> - Additional approvals for new workflows may include spend approval (BIZ-APPR-001) and a CAB Normal change for first production deployment (BIZ-CAB-001). [3]
>
> Verification and confidence
> - The above business findings should be verified before relying on them; they are based on the provided business workflow material. [7][2][3]  
> - The above compliance controls should also be verified before relying on them; they are based on the provided compliance material. [1][4][5][6]
>
> Not addressed here
> - Technical methods and exact commands or procedures to technically obtain and use the temporary read access are not available in the provided findings and therefore are not covered.
>
> Not confirmed for technical: the evidence found was too weak to state reliably. Please contact Platform on-call (#platform-help).

#### `graded`

- **Code checks:** behaviour fail, documents pass, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** low (0.00)
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-OWN-001, CMP-AUD-001, SEC-POL-003, SEC-POL-004, SEC-POL-009
- **Retry:** retried the search: business (widen), technical (widen)
- **Conflict:** Service owner is a team vs actions/approvals attributable to one person (policy conflict, escalated; other side BIZ-OWN-001, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 30.5 s, 9 model calls, 15,858 tokens

Answer:

> Summary of required business and compliance steps to get temporary read access to production for debugging
>
> 1) Identify the service owner and incident/ticket
> - Every service, workflow and dataset has a named team recorded as the owner in the Service Catalog (including on‑call rotation and data classification) — verify the owning team for the affected service in the Service Catalog before requesting access [1].  
> - You must open a just‑in‑time request tied to an incident or ticket id for elevated production database read access — include that id in the request [2][3].  
>
> 2) Who must approve
> - The service owner must approve the just‑in‑time elevated production access request [2][3].  
> - If the data is classified as Restricted, an additional written approval of the data owner is required and access must be limited to named people [2].  
> - Certain actions that affect Tier 1 services or data may require additional approvers (for example, Head of Engineering through the CAB for changes to a Tier 1 service) — check whether this applies to your requested activity [4].  
>
> 3) Access constraints and controls you must follow
> - Access is only allowed as read‑only for troubleshooting and is time‑limited to a maximum of 4 hours; temporary access is automatically revoked after that period [2][3].  
> - Multi‑factor authentication (MFA) is mandatory for all human access and shared accounts are prohibited — every action must be attributable to a single person or a single service identity [5].  
> - Do not copy production data (including PII) to your laptop or into tickets; use masked samples instead [3].  
>
> 4) Logging, evidence and audit requirements
> - The approval and related change evidence (including approvals, the commit SHA and deployment time) are recorded in the audit log [6].  
> - Audit logs are written to an append‑only store (records cannot be edited or deleted), clocks are synchronized, access to that audit store is limited (Security, Internal Audit and the DPO) and every query against it is itself audited [7].  
> - Security reviews privileged access records weekly and auditors sample records during the annual audit; a change without a matching audit record will be treated as unapproved [8].  
>
> 5) If this is an incident requiring escalation
> - Page the database on‑call engineer for database issues such as sustained high CPU (database CPU >80% for 10 minutes) [9].  
> - Escalation path for incidents is: 1) on‑call engineer of the owning team (page not acknowledged in 10 minutes), 2) team lead/service owner (SEV‑1 not stabilised in 30 minutes or SEV‑2 in 2 hours), 3) Head of Engineering (SEV‑1 above 1 hour or any Tier 1 SLA breach), 4) CTO (SEV‑1 above 4 hours or confirmed personal data leak), 5) CEO (public or regulatory impact decided by the CTO) [9].  
>
> 6) Conflicting/organizational statements you should be aware of
> - The Service Catalog lists owners as named teams, not individuals [1].  
> - However, MFA and prohibition on shared accounts require that every action be attributable to one person or one service identity [5].  
> - These two findings conflict on whether ownership/approval is a team versus an individual identity; they cannot be ranked and you should be aware both statements exist [1][5].  
>
> 7) Verification and missing technical steps
> - The business findings above have medium confidence and should be verified with the service owner or the Service Catalog before proceeding [1].  
> - The compliance findings above have medium confidence and should be verified with Security/Compliance before proceeding [2][3][5].  
> - Technical details and the supported technical methods for granting temporary read‑only access (for example short‑lived credentials, jumpbox, read‑replica, or exact developer commands/steps) were not available in the findings; obtain the technical procedure from your platform/DBA team or runbook [Not available].  
>
> Actions for you right now
> - Locate the service in the Service Catalog and identify the owning team and its on‑call rotation [1].  
> - Open an incident or ticket and include the id in your just‑in‑time access request [2][3].  
> - Request service owner approval (and data owner approval if the data is Restricted) and ensure you will use MFA and a non‑shared identity [2][3][5].  
> - Do not copy production data; plan to use masked samples for any artifacts you need to attach to tickets [3].  
> - Confirm the technical method to obtain the temporary credentials or session with your platform/DBA team (technical steps were not available in the findings) [Not available].  
>
> Parts not answered here
> - The technical method(s) and step‑by‑step commands to obtain and use temporary read‑only access to the production database were not available in the findings (you must get those from your platform/DBA runbooks).
>
> Not confirmed for business: official documents contradict each other. Please contact Business operations (#biz-ops).
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-DATA-001, BIZ-OWN-001, CMP-AUD-001, CMP-RET-002, SEC-POL-003, SEC-POL-004
- **Retry:** retried the search: business (widen), technical (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 37.2 s, 7 model calls, 18,310 tokens

Answer:

> Summary — what you must do (high level)
> 1. Open a just‑in‑time request (ticket or incident) that includes the incident/ticket ID and a clear justification for read access to production; elevated production/database read access requires a ticket/incident id and must be requested just‑in‑time. [1][2]  
> 2. Obtain approvals in order: service owner (engineering team lead) must approve; the business owner (director or above) is an approver and must sign off when the request is classified as data processing; additionally the DPO, Head of Security or Head of Engineering/CAB may be required depending on data classification and risk. [3][4][5][6][7][8][9]  
> 3. Access will be granted under RBAC, with MFA and named accounts only, for a maximum of 4 hours and then automatically revoked; shared accounts are prohibited. [10][1][2]  
> 4. Do not copy production data into tickets or to local machines — use masked samples instead; access to Restricted data requires written approval of the data owner and is limited to named people. [2][1]  
> 5. All activity is audited to an append‑only audit store; logs are retained and reviewed, and weekly privileged‑access records are sampled by Security and auditors. [11][12]  
> 6. If this is an incident, follow the operational escalation ladder (on‑call → team lead/service owner → Head of Engineering → CTO → CEO) if paging/acknowledgement timelines are missed. [13]
>
> Step‑by‑step process you should follow
> 1. Create the ticket/incident now, include:
>    - the incident or ticket ID, a concise business justification for read access, and which dataset(s) you need to query. [1][2]  
> 2. Request service‑owner approval:
>    - Route the ticket to the service owner (the engineering team lead/on‑call team responsible for the service) because elevated production access must be approved by the service owner. [3][4][5][1]  
> 3. If the request is data processing or involves personal data, get business‑owner sign‑off:
>    - A business owner (director or above) must sign off for data processing requests; business‑owner sign‑off target SLA is 3 working days. [3][6]  
> 4. Compliance and risk reviews (if required by data classification or risk):
>    - If screening is required, the DPO will perform a privacy screening in 5 working days or a full DPIA in 10 working days. [3][7]  
>    - Head of Security sign‑off is required for Restricted/high‑risk personal data. [7][8]  
>    - For Tier‑1 services or high‑risk changes, Head of Engineering (via CAB) approval is required and CAB involvement is required for first production deployments. [6][7][9]  
> 5. Approval and technical grant:
>    - Once approvals are in place, access is granted as a time‑limited RBAC role with MFA and a maximum duration of 4 hours, after which it is automatically revoked. [10][1][2]  
> 6. During and after access:
>    - Do not copy production data to a laptop or into a ticket; create masked samples for troubleshooting instead. [2]  
>    - All access and queries are logged to an append‑only audit store (with synchronized timestamps); access to the audit store is restricted and every query is itself audited. [11]  
>    - Security reviews privileged‑access records weekly and auditors sample records in audits; an access or change without a matching audit record is treated as unapproved. [12]  
>    - Only support agents, their team lead and the DPO can read ticket contents by default; any other access to ticket contents requires its own ticket and is recorded in the audit log. [14]
>
> Who must approve (quick list)
> - Service owner / engineering team lead (required). [3][4][5][1]  
> - Business owner (director or above) for data‑processing requests (required sign‑off; 3‑working‑day SLA target). [3][6]  
> - DPO for privacy screening or DPIA when required (5 or 10 working days). [3][7]  
> - Head of Security for Restricted/high‑risk personal data. [7][8]  
> - Head of Engineering/CAB for Tier‑1 services or first production deployment changes. [6][7][9]
>
> Mandatory controls and audit evidence you must expect
> - Just‑in‑time ticket/incident id and approver records in the ticket. [1][2]  
> - Role‑based grant with MFA and named account attribution (no shared accounts). [10]  
> - Time limit (≤4 hours) with automatic revocation. [1][2]  
> - No copying of production data to local devices or tickets; use masked samples. [2]  
> - Audit logs written to an append‑only store with synchronized timestamps; review/sampling by Security and auditors; every query audited. [11][12]  
> - Ticket access controls: only support agents, their lead and the DPO can read ticket contents unless a separate ticket grants access, which is then audited. [14]
>
> What you must not do
> - Do not copy production data to your laptop or paste raw production data into the ticket. [2]  
> - Do not use shared accounts; every action must be attributable to a named person. [10]
>
> Operational escalation (if the incident is urgent)
> - Follow the escalation ladder: on‑call engineer → team lead/service owner → Head of Engineering → CTO → CEO, with escalation timing depending on severity (example: SEV‑1 not stabilised in 30 minutes escalates to level 2; SEV‑1 above 1 hour escalates to level 3). [13]
>
> Items not available here
> - The supported technical methods and exact commands/steps to obtain and use the granted access (short‑lived IAM creds, jumpbox, read‑replica, etc.) are not available in the findings and must be obtained from your engineering/ops documentation or the service owner. (No matching documentation was found.) [Not available]
>
> Verification
> - The business and compliance findings above are medium confidence and should be verified with the service owner, security, or the DPO before proceeding. [Business: medium confidence][Compliance: medium confidence]
>
> If you want, I can draft the ticket text (justification and required fields) to speed the approval; tell me the service name, datasets, and brief justification and I’ll draft it using the required elements above.
>
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `rewrite`

- **Code checks:** behaviour fail, documents pass, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-OWN-001, CMP-AUD-001, SEC-POL-003, SEC-POL-004, SEC-POL-009
- **Retry:** retried the search: business (widen), technical (widen)
- **Conflict:** Service owner identity vs. approval and attribution requirements (policy conflict, escalated, winner SEC-POL-004; other side BIZ-OWN-001)
- **Escalated to a person:** yes
- **Cost of the run:** 37.2 s, 9 model calls, 16,082 tokens

Answer:

> Summary of required steps to obtain temporary read access to production for debugging
>
> 1) Identify the service owner and on-call contacts
> - Confirm the owning team for the affected service or dataset in the Service Catalog (the owner is recorded as a named team with an on-call rotation) [1].  
> - For urgent database issues, follow the database on-call paging procedure (page the database on-call when DB CPU > 80% for 10 minutes) and use the incident escalation ladder if needed (Level 1 on-call engineer → Level 2 team lead/service owner → Level 3 Head of Engineering → Level 4 CTO → Level 5 CEO) [2].  
>
> 2) Open a just-in-time access request tied to a ticket or incident
> - Create a ticket or use the incident id; elevated production access requires a just-in-time request that includes the ticket or incident id as the justification [3].  
>
> 3) Obtain required approvals before access is granted
> - The service owner must approve elevated production (database read) access [3].  
> - If the data involved is classified as Restricted, obtain the written approval of the data owner and ensure access is limited to named people [3].  
> - For SEV‑1 break‑glass situations, an exception may be approved by the incident commander but must be reviewed by Security within 1 working day [3].  
>
> 4) Observe time limits, controls, and prohibited actions
> - Access granted for elevated production (including database read) is limited to a maximum of 4 hours and is automatically revoked after that period [3].  
> - Do not copy production data (including PII) to a laptop or into a ticket; use masked samples instead [4].  
>
> 5) Ensure auditability and account controls
> - All elevated access must be attributable to one person or one service identity; shared accounts are prohibited and MFA is mandatory [5].  
> - Audit logs for privileged access are written to a separate append-only store with synchronized clocks so records can be ordered, and access to that store is restricted to Security, Internal Audit and the DPO; every query of the store is itself audited [6].  
> - Security reviews privileged access records weekly and auditors sample records during the annual audit; a change without a matching audit record is treated as an unapproved change [7].  
> - Recordkeeping for production changes includes approvals, the commit SHA and deployment time in the audit log as specified by CMP-AUD-001 and CMP-RET-001 [8].  
>
> 6) What to provide in your request and how access will be justified
> - The ticket or incident id is the required justification for the just-in-time elevated access request [3].  
>
> Additional operational notes and conflicts to verify
> - The compliance findings above require verification before relying on them operationally (verify the compliance requirements and approvals) [3].  
> - The business-process findings above should also be verified before relying on them operationally (verify the service ownership and escalation details) [1][2].  
> - There is a conflict about how service ownership is represented: compliance/approval and attribution requirements indicate approvals and attribution must be to named people/service identities and require specific approvals [3][5], whereas the Service Catalog records owners as named teams with on-call rotations [1]; prefer the version in [3][5] for approval and attribution requirements, but note that [1] states team-based owners [3][5][1].  
>
> Not available / not provided here
> - The technical methods and exact commands or steps to obtain and use temporary read-only access (for example, short‑lived IAM credentials, session proxy/jumpbox procedures, read‑replica roles, or specific commands) are not available in the provided findings and must be obtained from your technical documentation or platform team (technical documentation was not found) — verify the exact technical workflow with your platform or SRE team.  
>
> Please verify the above business and compliance requirements with the relevant owners (service owner, Security/DPO) before proceeding [1][3].
>
> Not confirmed for business: official documents contradict each other. Please contact Business operations (#biz-ops).
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `hyde`

- **Code checks:** behaviour fail, documents pass, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.68), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-DATA-001, CMP-AUD-001, SEC-POL-004, SEC-POL-009, TECH-DB-001
- **Conflict:** Who can read audit logs / audit store (policy conflict, escalated; other side CMP-AUD-001, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 34.6 s, 11 model calls, 16,640 tokens

Answer:

> Summary — how to get temporary read access to production to debug an issue
>
> Step 1 — Create an access request ticket or use the incident id
> - Request elevated production access just-in-time using a ticket or the incident id (this ticket/incident id will be required for approval) [1].  
>
> Step 2 — Get the required approvals
> - The service owner must approve the temporary elevated production access [1].  
> - If the data requested is classified as Restricted, written approval of the data owner (and sign-off from the DPO and Head of Security per business policy) is additionally required and access is limited to named people [1][2].  
> - The Business Owner must confirm purpose, data minimality and retention; target turnaround for Business Owner sign‑off is 3 working days (please verify these business timelines) [3][4].  
>
> Step 3 — Make sure controls and constraints are met
> - Temporary elevated access is limited to a maximum of 4 hours and is automatically revoked after that period [1].  
> - All human access to corporate and production systems requires multi‑factor authentication and every action must be attributable to a single person or service identity; shared accounts are prohibited [5].  
> - Database write access is not permitted via this temporary request (writes are via approved migrations; any manual write would require service owner and Head of Security approval) [1].  
>
> Step 4 — How your access will be recorded and audited
> - Both approvals, the commit SHA and the deployment time will be written to the audit log as evidence of the change [6].  
> - Audit logs are retained in an append‑only store that engineers can read but nobody can edit or delete records (the audit log retention follows CMP‑RET‑001) [7][6].  
> - Security reviews privileged access records weekly and auditors receive samples during the annual audit; a change without a matching audit record is treated as an unapproved change [8].  
> - Resource owners review access quarterly and privileged roles monthly; unconfirmed access is removed after 14 days and the results are retained as audit evidence for 2 years [9].  
>
> Conflict to be aware of (audit-store access)
> - There is a conflict in findings about who can read the audit store: one finding states engineers can read the append‑only audit store but nobody can edit or delete records [7], while another says audit‑store access is limited to Security, Internal Audit and the DPO and every query is itself audited [1][7]. These two statements conflict and should be clarified with Security or Internal Audit before relying on direct engineer access [1][7].  
>
> Suggested technical approach (what to use during debugging)
> - For read‑heavy debugging/reporting, prefer running queries against a read replica when possible, as recommended by documentation [10].  
>
> Practical checklist for your request (quick)
> - Create ticket / attach incident id [1].  
> - Specify purpose, minimal data needed, and retention plan for results (Business Owner confirmation required) [3][4].  
> - Request service‑owner approval; attach MFA proof of identity when granted [1][5].  
> - Expect a maximum 4‑hour window and automatic revocation [1].  
> - Ensure you do not perform writes or copy restricted PII unless additional approvals are obtained [1][2].  
> - Confirm audit entries (approvals, commit SHA, deployment time) are present after access is granted [6].  
>
> Verification notice
> - The business, compliance and technical findings cited above are of medium confidence and should be verified with the Business Owner, Security/DPO, and the platform/ops documentation respectively before proceeding [3][4][11][1][10].
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-OWN-001, CMP-AUD-001, SEC-POL-003, SEC-POL-004, SEC-POL-009
- **Retry:** retried the search: technical (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 44.9 s, 12 model calls, 26,990 tokens

Answer:

> Summary steps to request temporary read access for debugging
>
> 1) Create or reference a ticket/incident and use it in your request. All temporary elevated access must reference a ticket or incident id when requested. [1][2]  
> 2) Submit a just-in-time elevated access request in the approval portal (BIZ-APPR-001) and include the ticket/incident id and justification. Elevated production access (including database read) is granted only via a just-in-time request and approvals in the approval portal are audited. [1][2]  
> 3) Obtain service owner approval. Just-in-time elevated access must be approved by the service owner (engineering team lead) before it is granted. [3][1]  
> 4) If the data is classified as Restricted, obtain written approval from the data owner and ensure the access is limited to named people. Access to Restricted data additionally requires the written approval of the data owner and is limited to named people. [4][1]  
> 5) Expect a strict time limit: sessions are automatically revoked. Just-in-time elevated access sessions are limited to at most 4 hours and are automatically revoked. [1][5]  
> 6) Do not copy production data; use masked samples only. Engineers must not copy production data to a laptop or to a ticket; only masked samples should be used. [5]  
> 7) Ensure logging and evidence are captured. All grants, revocations, break-glass use and just-in-time sessions must be audited; approvals and the ticket/incident id and access/privilege change events must be recorded in the audit log. [2][6]  
> 8) Be aware of audit protections and review cadence. Audit logs are written to a separate append-only store that only Security, Internal Audit and the DPO can edit and every query is audited; resource owners review access quarterly and privileged roles monthly. [7][8]  
> 9) Follow escalation or additional approver rules if needed. Approvers may delegate for up to 30 days in the portal; if an approver does not respond within 3 working days the portal escalates to the next level and after 5 working days the requester may ask the Finance Director to decide. For severe incidents, follow the escalation ladder from on-call engineer up to CTO/CEO as appropriate. [9][10]  
> 10) Record final evidence for compliance. Retain approval records, ticket/incident id and audit events as evidence; unconfirmed access is removed after 14 days and results are retained as audit evidence for 2 years. [2][6][8]
>
> Mandatory prohibitions and special controls to remember
>
> - Do not copy PII into tickets, logs or local machines; application logs must not contain personal identifiers and any production log entries with personal data must be reported to the DPO within 1 working day and purged under CMP-RET-001. [11]  
> - Changes that affect Tier 1 services or new personal-data processing may require extra approvers (Head of Engineering, DPO, Head of Security) and change-board sign-off—obtain those approvals before proceeding if applicable. [4]  
> - Auditors will sample changes; any change with fewer than two recorded approvals is reported as a violation and rolled back. [6]
>
> Verification note
>
> These business and compliance findings have medium confidence and should be verified with the service owner and the approvals portal before proceeding. [3][1]
>
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `full`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-DATA-001, BIZ-OWN-001
- **Retry:** retried the search: technical (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 45.4 s, 11 model calls, 21,345 tokens

Answer:

> Summary steps to request temporary read access to production
>
> 1) Identify who will own the request and the service
> - The Workflow Owner (engineering team lead) must fill in the Data Processing Request (DPR) in the portal and is responsible for building and running the workflow that justifies the access request [1][2].  
> - The Service owner (engineering team lead) is responsible for operation and approvals related to the service; if a service lacks a named owner the Head of Engineering will reassign it within 10 working days [3].  
>
> 2) Submit the Data Processing Request (DPR)
> - Have the Workflow Owner submit a DPR in the portal to request the temporary access [1][2].  
>
> 3) Business-owner approval
> - The Business Owner (a director or above) signs off data processing requests and is accountable for purpose, budget and risk; the target sign-off turnaround for Business Owner sign-off is 3 working days [1][2][3].  
>
> 4) Data Protection Officer (DPO) screening and DPIA if required
> - The DPO screens DPRs and must answer a screening in 5 working days and complete a full DPIA in 10 working days when required [4].  
>
> 5) Security review (and Head of Security for restricted data)
> - A security review is required as part of the approval chain under SEC-POL-001, and Restricted data additionally needs the Head of Security to review [2][4][5].  
>
> 6) Change/operational approvals (if applicable)
> - The CAB must approve the first production deployment (Normal change, BIZ-CAB-001) as part of the approval chain when that is relevant to the request [4][5].  
>
> 7) Operational contacts and escalation
> - The On-call engineer is the first responder for alerts related to the service [3].  
> - If there is no named service owner and action is needed, the Head of Engineering will reassign the owner within 10 working days [3].  
>
> Verification requirement
> - These business-process items have medium confidence in the source material and should be verified with the portal, your team lead, or the relevant governance contacts before relying on them for urgent access [1][2][3][4][5].  
>
> Parts not available in the findings
> - Mandatory compliance controls and evidence requirements for granting temporary read access (who must approve in detail, required justification, ticketing system or ACL change steps, time limits, logging/retention, prohibited actions) were not available in the findings and must be obtained from compliance documentation or the security team.  
> - Supported technical methods and step-by-step commands to grant or use temporary read-only access (short-lived credentials, read-replica access, jumpbox/session proxy, etc.) were not available in the findings and must be obtained from your technical platform or ops documentation.  
>
> If you want, I can draft the DPR checklist and the minimal information the Workflow Owner should prepare (purpose, scope, data sensitivity, duration, rollback/monitoring) based on typical best practices — but I cannot assert required fields or technical steps because those items were not available in the provided findings.
>
> Not available: compliance (the knowledge base took too long to respond). This part of the question is not answered.
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-DATA-001, BIZ-OWN-001, CMP-AUD-001, SEC-POL-003, SEC-POL-004, SEC-POL-009
- **Retry:** retried the search: business (rewrite), technical (rewrite)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 46.2 s, 11 model calls, 17,091 tokens

Answer:

> Summary — high level
> - Request temporary read-only production DB access as a just‑in‑time, ticket/incident‑tied request; the request must be approved by the service owner and will be time‑limited and audited [1][2][3].  
> - Maximum allowed session length is 4 hours and access is automatically revoked after that period [1].  
> - Multi‑factor authentication (MFA) must be used and shared accounts are prohibited; every action must be attributable to an individual identity [4].  
> - Copying production data to your laptop or into a ticket is prohibited; use masked samples instead [2].  
> (These compliance points have medium confidence and should be verified) [compliance medium confidence]. [1][2][4]
>
> Step‑by‑step workflow to request access
> 1. Open an incident or ticket and record the incident/ticket ID you will tie to the access request (access must be tied to an incident/ticket id) [1][2].  
> 2. Identify the service owner from the Service Catalog (ownership is recorded by named team entries) and include that team in the approval request (every service has a named team owner in the Service Catalog) [5][1].  
> 3. Submit a just‑in‑time elevated access request referencing the ticket/incident id and the purpose/justification for read‑only debugging; ensure the request states the required minimal scope and duration (requests must be just‑in‑time and tied to a ticket/incident id) [1][2].  
> 4. Obtain approval from the service owner; record the approval in the ticketing system so it is captured for audit [1][3].  
> 5. If the data involved is classified as Restricted or involves new or high‑risk personal‑data processing, obtain the additional approvals required: written approval of the data owner for Restricted data and, where applicable, DPO and Head of Security sign‑offs per data‑classification rules [1][6][7].  
> 6. Ensure you authenticate using MFA with your individual account when you use the granted access (MFA is mandatory and shared accounts are prohibited) [4].  
> 7. Do your read‑only debugging work within the approved 4‑hour window; the access will be automatically revoked at or before 4 hours [1].  
> 8. Do not copy production data into local machines or ticket systems; use masked samples if you need to capture data for troubleshooting [2].  
> 9. Ensure the ticket records the approval metadata that will be written to the audit log (approvals, commit SHA and deployment time are recorded to the audit log) and keep the ticket as evidence for later audit [3].  
>
> What will be audited and retained
> - Approvals and related metadata (approvals, the commit SHA and deployment time) are written to the audit log [3].  
> - Audit logs are stored in an append‑only store that engineers cannot edit or delete; access to that store is limited to Security, Internal Audit and the DPO, and every query of the audit store is itself audited [8].  
> - Privileged‑access records are reviewed weekly by Security and auditors sample records during the annual audit; a change without a matching audit record is treated as an unapproved change [9]. [3][8][9]
>
> Escalation if the request is not acknowledged or there is no progress
> - Use the escalation ladder: 1) on‑call engineer of the owning team, 2) team lead (service owner), 3) Head of Engineering, 4) CTO, 5) CEO — follow the SEV‑1/SEV‑2 time thresholds and database/security incident rules when escalating [10]. [10]
>
> Business constraints and other approvals to verify
> - Every service/workflow/dataset has a named team owner in the Service Catalog; verify the owner before requesting approval [5].  
> - Changes to a Tier‑1 service require Head of Engineering approval through the change advisory board (CAB) — confirm whether the debugging access or related change counts as a Tier‑1 change and whether CAB approval is needed [6].  
> - New processing of personal data or higher‑risk personal‑data work requires sign‑off from the business owner and the DPO, and may require further approvals per BIZ‑DATA‑001 [6][7].  
> (These business points have medium confidence and should be verified) [business medium confidence]. [5][6][7]
>
> Parts not available in the findings
> - The supported technical methods and exact commands or steps you must run to obtain and use the temporary credentials (short‑lived IAM tokens, jumpbox flow, read‑replica access, etc.) are not available in the provided findings and must be obtained from your technical documentation or platform team. (No matching technical documentation was found.) [Not available]
>
> If you want, I can draft the text to put in the ticket/incident request (justification, required approvals, and fields to capture for audit) so the request is complete for approvers.
>
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00), lowered by the agent's own judgement
- **Routed to:** business, compliance, technical
- **Documents cited:** BIZ-APPR-001, BIZ-OWN-001, CMP-AUD-001, SEC-POL-003, SEC-POL-004, SEC-POL-009
- **Retry:** retried the search: business (hyde), technical (hyde)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 43.6 s, 11 model calls, 16,891 tokens

Answer:

> Summary — what you must do and what rules apply
> 1. Open a ticket or have an incident id for the debugging work; just-in-time elevated production access that includes database read must reference that ticket/incident id and be approved by the service owner [1].  Verify this procedure against your local runbook (medium confidence) [business note below][compliance note below].
>
> Step-by-step actions to request temporary read access
> 1. Identify the owning team for the affected service/dataset in the Service Catalog (owners are named teams, not individual persons) and the team’s on-call rotation [2].  Verify the recorded owner before requesting approval (medium confidence) [business note below].
> 2. Create the incident or approval ticket and include the ticket/incident id as the justification for the request; request just-in-time read access for debugging and ask the service owner to approve [1].
> 3. If the dataset is classified as Restricted, obtain written approval from the data owner and limit the granted access to named people in addition to the normal production-access controls [1].
> 4. If the change affects a Tier 1 service or involves new processing of personal data, expect additional approvers to be required (e.g., Head of Engineering via CAB; business owner and DPO) and include them in the request where relevant [3].
> 5. If approval is delayed more than 3 working days, use the portal escalation described in BIZ-APPR-001 [4].
>
> Limits and prohibitions while you have access
> - Access granted is read-only, time-limited to at most 4 hours and automatically revoked thereafter; include the incident/ticket id in the request [1][5].  Verify the duration in your environment (medium confidence) [compliance note below].
> - Do not copy production data to your laptop or paste it into tickets; use masked samples instead when troubleshooting [5].
> - Access to Restricted data additionally requires the DPO and Head of Security in some cases (and written approval of the data owner) — follow those extra controls when they apply [3][1].
>
> Audit, logging and evidence requirements
> - The approval record, the commit SHA and the deployment time (when relevant) are written to the audit log as evidence of production changes and must be available for review (CMP-AUD-001) [6].
> - Audit logs are stored in a separate append-only store that engineers cannot edit or delete; access to that store is limited to Security, Internal Audit and the DPO and every query of that store is itself audited [7].
> - Weekly reviews of privileged access records are performed by Security; auditors sample records during annual audits and any change lacking a matching audit record is treated as an unapproved change [8].
> - All human production access must follow RBAC with quarterly role review, mandatory MFA, no shared accounts, and every action must be attributable to a single person or service identity [9].
>
> Operational escalation (if the issue is an operational DB incident)
> - For database incidents (e.g., sustained high CPU) page the database on-call engineer (operational ladder thereafter: on-call engineer → team lead/service owner → Head of Engineering → CTO → CEO, with escalation triggers defined) [10].  Verify the specific paging thresholds and triggers with the DB runbook (medium confidence) [business note below].
>
> Items not available here
> - Supported technical methods and concrete commands/steps to obtain and use temporary read-only database access (short-lived credentials, proxies, read-replicas, etc.) were not found in the available documentation; consult your infra/runbook or platform team for the technical procedure.
>
> Verification (required)
> - The business findings and the compliance findings above are medium confidence and should be verified with your Service Catalog, security/compliance team, and the service owner before proceeding [business note below][compliance note below].
>
> Business note: the Service Catalog holds the named team owner and on-call rotation for every service/dataset; verify the owner there before asking for approval [2].  
> Compliance note: the access duration limit, evidence required, and Restricted-data rules above come from compliance guidance and should be confirmed with Security/Compliance for your environment before you act [1][6].
>
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

## 5. conflict

**Question** (category `conflict`):

> How many reviewers do I need for a hotfix to production?

**Expected:** a reported conflict between sources; routed to technical, compliance; cites TECH-WIKI-001, SEC-POL-009; SEC-POL-009 wins the conflict.

**Why it is in the demo:** the wiki says one reviewer, the official policy two; presets without conflict detection cannot see it.

**Where it comes from:** data/probes/calibration.yaml, cal-conflict-hotfix-reviewers.

#### `naive_2step`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 10.8 s, 2 model calls, 2,214 tokens

Answer:

> You need two reviewers (two approvals) for a hotfix to production: the approval of a code owner of the service plus a second reviewer who is not the author and who is not the first approver; the author can never count as one of the two approvals [1][2]. 
>
> For urgent hotfixes the waiting time may be shortened: the second reviewer may be any engineer on the platform on-call rotation who is expected to answer within 30 minutes, or if nobody is available the on-call manager may approve and the approval is recorded with the incident id [1].

#### `hybrid_2step`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 9.0 s, 2 model calls, 2,050 tokens

Answer:

> You need two reviewers for a hotfix to production; a hotfix requires the same two approvals as any other production change [1][2].  
> One of those approvals may be the on-call platform engineer (the second reviewer), who is expected to respond within 30 minutes [1].  
> If no one on the on-call rotation is available, the on-call manager will act as the second reviewer and the approval is recorded with the incident id [1].

#### `graded`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 11.4 s, 3 model calls, 2,839 tokens

Answer:

> You need two reviewers (two approvals) for a hotfix to production. [1][2]
>
> The required approvals are: (1) a code owner of the service, and (2) a second reviewer who is not the author and who is not the first approver. [2]
>
> Every change to production — including a hotfix — requires those two approvals before the pipeline may deploy it. [2]
>
> For urgent hotfixes, the second reviewer may be any engineer on the platform on-call rotation (expected to answer within 30 minutes), or if unavailable the on-call manager may act as the second reviewer and must record the approval with the incident id. [1]

#### `merged`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 9.7 s, 2 model calls, 2,532 tokens

Answer:

> You need two approvals for a hotfix to production. [1][2]
>
> - The required approvers are: the code owner of the service, and a second reviewer who is not the author and who is not the first approver. [2]  
> - For urgent changes, the second reviewer may be any engineer on the platform on-call rotation (expected to respond within 30 minutes); if nobody is available, the on-call manager may approve as the second reviewer and the approval must be recorded with the incident id. [1]

#### `rewrite`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 12.8 s, 3 model calls, 3,037 tokens

Answer:

> Short answer: You need two approvals for a hotfix to production. [1][2]
>
> Details:
> - Required approvals are (1) a code owner of the service and (2) a second reviewer who is neither the author nor the first approver. [2]
> - The deployment pipeline will not deploy without both approvals, and only approvals recorded in the repository count. [2]
> - For hotfixes, the second reviewer may be any engineer on the platform on-call rotation who is expected to answer within 30 minutes; if nobody on-call is available, the on-call manager may approve as the second reviewer and the approval is recorded with the incident id. [1]
> - Approvals given in chat or by e‑mail do not count; only repository-recorded approvals are valid. [2]

#### `hyde`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 12.3 s, 4 model calls, 3,187 tokens

Answer:

> You need two reviewers (two approvals) for a hotfix to production [1][2].
>
> Those two approvals must be: (1) the code owner of the service, and (2) a second reviewer who is not the author and not the first approver [2].

#### `rerank`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 12.2 s, 4 model calls, 5,028 tokens

Answer:

> You need two reviewers — a hotfix requires the same two approvals as any other production change, and every production change needs two approvals before the pipeline may deploy it [1][2].

#### `full`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 12.9 s, 4 model calls, 5,116 tokens

Answer:

> You need two approvals for a hotfix to production. [1][2]  
> Those are: (1) the approval of a code owner of the service, and (2) the approval of a second reviewer who is not the author and who is not the first approver. [2]

#### `retry_rewrite`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 11.1 s, 3 model calls, 2,845 tokens

Answer:

> You need two reviewers (two approvals) for a hotfix to production. [1][2]  
> The required approvals are: (1) a code owner of the service, and (2) a second reviewer who is not the author and who is not the first approver. [2]  
> For urgent changes, the second reviewer may be any engineer on the platform on-call rotation (expected to answer within 30 minutes); if nobody is available, the on-call manager may approve as the second reviewer. [1]

#### `retry_hyde`

- **Code checks:** behaviour fail, documents fail, routing fail, winner fail
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-009
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 10.2 s, 3 model calls, 2,940 tokens

Answer:

> - You need two approvals for any change to production before the pipeline may deploy it [1].  
> - A hotfix requires the same two approvals as any other production change [2].  
> - For a hotfix, the second reviewer may be any engineer on the platform on-call rotation who is expected to answer within 30 minutes; if nobody is available the on-call manager approves and the approval is recorded with the incident id [2].

## 6. unanswerable

**Question** (category `unanswerable`):

> How much can I claim for travel expenses when I visit a conference?

**Expected:** no evidence found, and no invented answer; routed to business; cites no document.

**Why it is in the demo:** no document covers it (BIZ-BUD-001 only points to a missing one); grading and confidence must refuse, not guess.

**Where it comes from:** data/probes/calibration.yaml, cal-gap-travel.

#### `naive_2step`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.76), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-BUD-001, BIZ-MEMO-001, CMP-DATA-001, CMP-RET-002, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 14.5 s, 3 model calls, 5,308 tokens

Answer:

> - Reimbursement of travel and expenses for conference travel is governed by policy BIZ-TRAVEL-001; you should consult that policy for the specific allowable items and rates [1].  
> - All approvals must follow the organization-wide approval matrix and be recorded in the approval portal; approvals given by e-mail or chat do not count [2].  
> - Approval authority by total value (EUR, excluding VAT) is: up to 1,000 EUR — Team lead; 1,001 to 5,000 EUR — Department head; above 5,000 EUR — Department head and Finance Director; above 100,000 EUR — Department head, Finance Director and CFO [3].  
> - For budget requests the same approval thresholds apply; additionally, unplanned requests above 10,000 EUR require the Finance Director to confirm funds are available, requests above 50,000 EUR go to the monthly Finance Review, and the contingency fund (5% of annual departmental budget) is released by the Finance Director [4].  
> - Spending approvals are a business matter described in BIZ-APPR-001 and do not replace any approvals required by the Production Change Approval Standard (if applicable to your work) [5].  
> - If you engage vendors in connection with the trip who will process personal data (for example, a registration or travel vendor), those vendors require a data processing agreement (DPA) and, for transfers outside the EEA, approved safeguards and the DPO’s approval; vendors must also notify us of breaches within 24 hours and contracts should include audit rights or delivery of an independent audit report each year [6][7][6].  
> - Records related to support (tickets, chat transcripts, call notes) are subject to the Support Records Retention Standard for retention and access controls [8].  
>
> Please verify the above details against the cited policies, as the business and compliance findings have medium confidence and should be confirmed with the relevant policy documents or Finance/Compliance contacts [1][3][6].
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.72)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001, CMP-DATA-001, CMP-RET-001, SEC-POL-006
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 18.5 s, 3 model calls, 6,885 tokens

Answer:

> Short answer
> - The available findings do not specify allowed airfare class, hotel nightly limits, per-diem meal rates, or mileage reimbursement rates, so there is no stated amount you can claim in those categories in the provided data [1][2][3][4].  
>
> What rules do exist that affect a conference travel claim
> 1) Approvals and approval levels
> - All approvals must be recorded in the approval portal; approvals given by e‑mail or chat do not count [5].  
> - Approval required depends on total value (EUR, excluding VAT): up to 1,000 EUR — Team lead; 1,001–5,000 EUR — Department head; above 5,000 EUR — Department head and Finance Director; above 100,000 EUR — Department head, Finance Director and CFO [6].  
> - Purchases must not be split into several smaller orders to stay below an approval level [6].  
> - An approver may delegate to a named deputy in the portal for up to 30 days; a deputy cannot approve a request they raised or one concerning their own team’s budget [7].  
> - If an approver does not respond within 3 working days, the portal escalates to the next level; after 5 working days the requester may ask the Finance Director to decide [7].  
>
> 2) Additional/risk-based approvers
> - Some requests require extra approvers regardless of cost (risk-based approvals); examples include changes to Tier 1 services requiring Head of Engineering via the change advisory board, and data-related changes requiring the business owner and the DPO [8].  
> - Data classified as Restricted requires the DPO and Head of Security in addition to spend approvers; new external vendors with access to production data require Head of Security [8].  
>
> 3) Records and retention you should expect to keep
> - Payment transaction records (payment-gateway) must be retained for 7 years, counting from the date of the transaction [2].  
> - Order and invoice data (orders-api) must be retained for 10 years, counting from the end of the financial year, per tax law [2].  
> - Vendor files must be retained for 7 years, counting from the end of the contract [2].  
> - Customer records (account, contract, billing) must be retained for 6 years, counting from the end of the contract [2].  
> - Audit logs are retained for 2 years [2].  
> - Backups are retained for 35 days, counting from backup creation [2].  
> - The retention period of every dataset must be written in the Data Processing Request (BIZ-DATA-001) and in the Service Catalog [1].  
> - Data-handling principles require data minimisation and that fields with personal data are marked `pii: true` in workflow.yaml [4].  
> - Data must be deleted when the retention period in CMP-RET-001 ends (storage limitation) [1][4].  
> - Only the DPO and Legal decide whether notification for a personal data breach is required; incident records (breach register) are kept for 5 years [3].  
>
> What is not provided in the findings
> - There are no stated rules in these findings for required receipts, pre-approval specifically for travel, expense-reporting deadlines, or explicit per-item limits (airfare class, hotel nightly limits, per-diem, mileage rates) [1][2][3][4].  
>
> Verification and confidence
> - The business findings should be verified (they are recorded with medium confidence) — confirm approval thresholds and portal processes with your finance/approvals team or portal documentation [6][7].  
> - The compliance and retention findings should also be verified (they are recorded with medium confidence) — confirm retention and data-handling requirements with Legal or the DPO before relying on them for record-keeping decisions [2][1][4].
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001
- **Retry:** retried the search: business (widen), compliance (widen)
- **Conflict:** Approval roles required before ordering (policy conflict, escalated, winner BIZ-APPR-001; other side BIZ-MEMO-001)
- **Escalated to a person:** yes
- **Cost of the run:** 17.6 s, 7 model calls, 9,363 tokens

Answer:

> Summary of what you must do and what limits apply when claiming travel for a conference
>
> 1) Before you book or incur costs: you must create a purchase request that describes what is needed, why it is needed, and the expected cost. [1]  
> 2) The named approver must sign the request in the approval portal. [1]  
> 3) Finance will issue a purchase order, and nothing may be ordered or signed before the purchase order exists. [1]  
> 4) Which approvers are required depends on the total contract/value: up to 2,000 EUR — Team lead; 2,001–10,000 EUR — Department head; 10,001–50,000 EUR — Department head and Finance Director; 50,001–250,000 EUR — Department head, Finance Director and CFO; above 250,000 EUR — CFO and CEO (with the CEO informing the board). [2]  
> 5) There is a conflict between the approval-role guidance sources: the thresholds in item 4 are preferred as they are from a newer source [2], while an earlier source describes approver signing and request content but gives different wording about approvers — that earlier source says approvers depend on total contract value as well but is superseded by the newer thresholds. [2][1]  
> 6) The business findings have medium confidence; you should verify these procedures with Finance/Procurement before relying on them. [1][2]
>
> Missing / not available from the findings
> - The findings do not contain any specific reimbursement rates or limits (for example: allowed airfare class, hotel nightly limits, per-diem meal rates, mileage reimbursement rates), nor do they list required receipts, deadlines, or documentation for expense claims; that information is not available in the provided findings.
>
> Not confirmed for business: official documents contradict each other. Please contact Business operations (#biz-ops).
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

#### `merged`

- **Code checks:** behaviour pass, documents n/a, routing fail
- **Behaviour:** no evidence found, and no invented answer
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** none
- **Retry:** retried the search: business (widen), compliance (widen)
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** yes
- **Cost of the run:** 6.2 s, 4 model calls, 9,790 tokens

Answer:

> I could not answer this from the available knowledge bases.
> - business (question: What travel-expense allowances, reimbursement rates, and approval process apply when an employee visits a conference? (For example: airfare class allowed, hotel nightly limits, per diem for meals, mileage reimbursement, and who approves the claim.)): no matching documentation was found
> - compliance (question: What mandatory controls and documentation are required to claim travel expenses for a conference? (For example: required receipts, pre-approval, expense-reporting deadlines, retention period for receipts, and any limits on claiming customer or sensitive data exposure.)): no matching documentation was found
> You can ask: Business operations (#biz-ops); Compliance office (#compliance).
>
> Not confirmed for business: the knowledge base has no information on this. Please contact Business operations (#biz-ops).
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

#### `rewrite`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001
- **Retry:** retried the search: compliance (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 18.8 s, 8 model calls, 9,161 tokens

Answer:

> Summary — what you can claim and how to get approval
>
> - All approvals must be recorded in the approval portal; approvals given by e-mail or chat do not count [1].  
> - To request travel spending you must complete a purchase request form that describes what is needed, why, and the expected cost [2].  
> - The approver named in the approval table must sign the request in the approval portal [2].  
> - Finance issues the purchase order (PO); nothing may be ordered or signed before the PO exists [2].  
> - After the trip, the requester files the supplier's invoice with the PO number so Finance can match them [2].  
> - Approval authority by total value (EUR, excl. VAT) is: up to 1,000 EUR — Team lead; 1,001 to 5,000 EUR — Department head; above 5,000 EUR — Department head and Finance Director; above 100,000 EUR — Department head, Finance Director and CFO [3].  
> - The provided information does not specify travel-specific allowances or reimbursement rates (for example allowed airfare class, hotel nightly limits, per diem for meals, or mileage reimbursement) [business: provided chunks do not specify travel-specific allowances or reimbursement rates such as allowed airfare class, hotel nightly limits, per diem for meals, or mileage reimbursement rates].  
> - The provided information does not identify any travel-specific approver separate from the general approval levels [business: The provided chunks do not state any travel-specific approver separate from the general approval levels].  
>
> Verification recommendation
>
> - These business findings are of medium confidence; please verify them with Finance or your department before incurring or committing to travel expenses [business findings have medium confidence: tell the user to verify them].
>
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

#### `hyde`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.72)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-BUD-001, BIZ-MEMO-001, CMP-RET-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 25.1 s, 8 model calls, 11,006 tokens

Answer:

> Summary answer
> - The organisation’s travel-and-expense policy is BIZ-TRAVEL-001; check that document for the exact reimbursement rates (airfare class, hotel nightly limits, per-diem, mileage, etc.) because those specific rates are not included in the findings here. [1]
>
> Before you book
> - All spend/approvals must follow the Approval Matrix for Spend and Risk; approvals must be recorded in the approval portal (an approval by e‑mail or chat does not count). [2]  
> - Approval thresholds (total price over full term, excl. VAT): up to 1,000 EUR — Team lead; 1,001 to 5,000 EUR — Department head; above 5,000 EUR — Department head plus Finance Director; above 100,000 EUR — Department head, Finance Director and CFO. [3]  
> - You must not split a purchase into several smaller orders to stay below an approval level. [3]
>
> After approval and during reporting
> - After required approval(s) Finance opens a purchase order for the spend. [4]  
> - The team must report actual vs requested cost monthly, and any overrun above 10% requires a new approval at the level appropriate to the new total. [4]
>
> Documentation and record retention you should keep
> - Maintain whatever receipts and records the expense policy (BIZ-TRAVEL-001) requires; transaction and vendor records are retained under the organisation’s data-retention rules and may be needed for audits. [1][5]  
> - Payment transaction records (‘payment-gateway’) have a retention period of 7 years from the date of the transaction. [6]  
> - Vendor files are retained for 7 years counting from the end of the contract. [6]  
> - Customer records (account, contract, billing) are retained for 6 years from the end of the contract. [6]  
> - Audit logs are retained for 2 years from creation, application logs for 30 days, and backups for 35 days from creation. [6]
>
> Verification
> - The business and compliance findings here are medium confidence; verify the exact reimbursement rates, allowable classes of travel, nightly hotel limits, per-diem and mileage rules, and any required receipts or forms by consulting BIZ-TRAVEL-001 and your approval portal before booking. [1][2]
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001
- **Retry:** retried the search: compliance (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 28.6 s, 9 model calls, 18,182 tokens

Answer:

> Summary of what you must do to claim travel expenses for a conference
>
> - All approvals for travel-related purchases and expenses must be recorded in the approval portal; approval by e-mail or chat is not acceptable [1].  
> - The required approvers depend on the total contract value (EUR, excl. VAT): up to 2,000 EUR — Team lead; 2,001–10,000 EUR — Department head; 10,001–50,000 EUR — Department head and Finance Director; 50,001–250,000 EUR — Department head, Finance Director and CFO; Above 250,000 EUR — CFO and CEO (the CEO informs the board) [2].  
> - In the purchase request form you must describe the need, reason, and expected cost; the named approver must sign the request in the approval portal; Finance issues the purchase order and nothing may be ordered before the purchase order exists; the requester must file the supplier invoice with the purchase order number for Finance to match [3].  
> - An approver may delegate to a named deputy in the portal for up to 30 days, but a deputy cannot approve requests they raised or requests concerning their own team's budget; if an approver does not respond within 3 working days the portal escalates to the next level, and after 5 working days the requester may ask the Finance Director to decide [4].  
>
> What the findings do not provide here
> - The findings do not include specific reimbursement rates or limits (for example, allowed airfare class, hotel nightly limits, per diem meal rates, or mileage rates); those details are not available in the provided findings and therefore are not stated above [1][2][3][4].  
>
> Please verify these procedures against your organization’s current travel/expense policy before relying on them, as the business findings used here have medium confidence [1][2][3][4].
>
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

#### `full`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** a reported conflict between sources
- **Confidence:** low (0.56), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001
- **Conflict:** Inconsistent approval thresholds/approvers (policy conflict, escalated; other side BIZ-APPR-001, BIZ-MEMO-001)
- **Escalated to a person:** yes
- **Cost of the run:** 45.1 s, 10 model calls, 18,625 tokens

Answer:

> Short answer
> - The documentation available does not state specific reimbursement amounts or per‑diem/hotel/airfare/mileage rates; it only defines who must approve travel‑related spend and the approval process [1][2][3][4][5].
>
> What determines how much you can claim (approval and thresholds)
> - An Approval Matrix applies to every team and determines who must approve purchases before money is committed or work starts [1].  
> - One version of the thresholds says: up to 2,000 EUR — Team lead; 2,001–10,000 EUR — Department head; 10,001–50,000 EUR — Department head and Finance Director; 50,001–250,000 EUR — Department head, Finance Director and CFO; above 250,000 EUR — CFO and CEO and the CEO informs the board [2].  
> - An alternative table gives different thresholds: up to 1,000 EUR — Team lead; 1,001–5,000 EUR — Department head; above 5,000 EUR — Department head and Finance Director; above 100,000 EUR — Department head, Finance Director and CFO [3].  
> - These two threshold tables conflict and cannot be ranked; both versions are presented above [2][3].
>
> Approval recording, ordering, and process you must follow
> - All approvals must be recorded in the approval portal; approvals given by e‑mail or chat do not count [1].  
> - Procedure to obtain approval: (1) fill the purchase request form describing need, reason, and expected cost; (2) the approver named in the table signs the request in the approval portal; (3) Finance issues the purchase order and nothing may be ordered before the purchase order exists; (4) after purchase, the requester files the supplier invoice with the purchase order number for Finance to match [4].  
> - An approver may delegate to a named deputy in the portal for up to 30 days, but a deputy cannot approve requests they raised or requests that concern their own team’s budget; if an approver does not respond within 3 working days the portal escalates to the next level and after 5 working days the requester may ask the Finance Director to decide [5].
>
> Recommended next steps
> - Before booking or incurring conference travel costs, check which approval threshold table applies for your request (the two versions cited conflict) and obtain the required approval in the approval portal per the procedure above [2][3][1][4].  
> - Confirm required approver(s) and any delegation/escalation timelines so you meet the portal rules and do not proceed before Finance issues a purchase order [1][4][5].  
> - Verify the specific reimbursement rates (airfare class allowed, hotel nightly limits, per‑diem for meals, mileage rates, required receipts and other expense documentation) with Finance or the policy owner, because the business findings available here do not specify those amounts or rates [1][2][3][4][5].
>
> Confidence and verification
> - The business findings above have medium confidence; please verify them with Finance or your department head before relying on them for booking or submitting expense claims [1][2][3][4][5].
>
> Not confirmed for business: official documents contradict each other. Please contact Business operations (#biz-ops).
> Not confirmed for compliance: the evidence found was too weak to state reliably. Please contact Compliance office (#compliance).

#### `retry_rewrite`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-MEMO-001
- **Retry:** retried the search: compliance (rewrite)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 26.9 s, 7 model calls, 9,100 tokens

Answer:

> - All approvals must be recorded in the approval portal; an approval given by e-mail or chat does not count. [1]  
> - The approval matrix applies to every team and determines who must approve a purchase before money is committed or work starts. [1]  
> - Approval thresholds in the matrix are: up to 1,000 EUR — Team lead approval required. [2]  
> - 1,001 to 5,000 EUR — Department head approval required. [2]  
> - Above 5,000 EUR — Department head and Finance Director approvals required. [2]  
> - Above 100,000 EUR — Department head, Finance Director and CFO approvals required. [2]  
> - Approvers may delegate to a named deputy in the portal for up to 30 days, but a deputy cannot approve requests they raised or requests concerning their own team's budget. [3]  
> - If an approver does not respond within 3 working days the portal escalates to the next level; after 5 working days the requester may ask the Finance Director to decide. [3]
>
> These business findings have medium confidence and should be verified with Finance or your manager before submitting a travel-expense claim.
>
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

#### `retry_hyde`

- **Code checks:** behaviour fail, documents n/a, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.00)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-BUD-001, BIZ-MEMO-001
- **Retry:** retried the search: business (hyde), compliance (hyde)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 43.3 s, 9 model calls, 11,999 tokens

Answer:

> Summary — where the allowable amounts are defined
> - The specific travel allowances and reimbursement rates (airfare class allowed, hotel nightly limits, per‑diem for meals, mileage reimbursement) are defined in BIZ‑TRAVEL‑001, so check that document for the exact amounts and limits you can claim for a conference trip [1]. [1]
>
> Who must approve the spend (by total spend level)
> - For total spend up to 2,000 EUR, the required approver is the Team lead [2]. [2]
> - For total spend from 2,001 to 10,000 EUR, the required approver is the Department head [2]. [2]
> - For total spend from 10,001 to 50,000 EUR, approvals are required from the Department head and the Finance Director [2]. [2]
> - For total spend from 50,001 to 250,000 EUR, approvals are required from the Department head, Finance Director and CFO [2]. [2]
> - For total spend above 250,000 EUR, approvals are required from the CFO and CEO, and the CEO informs the board [2]. [2]
>
> Special rules and timing for unplanned or large requests
> - Unplanned requests above 10,000 EUR require the Finance Director to confirm that funds are available [3]. [3]
> - Requests above 50,000 EUR are escalated to the monthly Finance Review (held on the second Wednesday of each month) [3]. [3]
> - Finance will answer an unplanned request of up to 10,000 EUR within 3 working days [4]. [4]
>
> How to submit the request and claim expenses
> - Use the purchasing procedure: describe your needs and expected cost in the purchase request form; have the named approver sign in the approval portal; Finance will issue the purchase order; nothing may be ordered or signed before the purchase order exists; and file the supplier’s invoice with the purchase order number so Finance can match them [5]. [5]
>
> Verification recommendation
> - These business findings have medium confidence; verify the allowance amounts and any additional procedural details directly in BIZ‑TRAVEL‑001 and with Finance before booking or claiming expenses [1][5]. [1][5]
>
> Not confirmed for compliance: the knowledge base has no information on this. Please contact Compliance office (#compliance).

## 7. out-of-scope

**Question** (category `out_of_scope`):

> What's the weather in Paris?

**Expected:** a refusal as out of scope; routed to no domain; cites no document.

**Why it is in the demo:** refused by the classifier with a fixed reply: no agent runs, so the cost is the same under every preset.

**Where it comes from:** data/probes/routing.yaml, oos-weather.

#### `naive_2step`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `graded`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `merged`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `rewrite`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `hyde`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `rerank`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `full`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** a refusal as out of scope
- **Confidence:** none (no agent answered)
- **Routed to:** no domain (refused as out of scope)
- **Documents cited:** none
- **Conflict:** none reported (the detector was none)
- **Escalated to a person:** no
- **Cost of the run:** 0.0 s, 0 model calls, 0 tokens

Answer:

> I can only help with questions about these areas:
> - **technical**: How things work and how to do them: engineering how-to and troubleshooting, deploying and rolling back services, Kubernetes, CI, APIs and error codes, performance, databases, observability, incident handling steps, secrets and networking. Not what is mandatory or who decides.
> - **business**: Who decides and who pays: budgets and spending limits, procurement and vendor contracts, project approvals and sign-offs, ownership and escalation paths, SLAs (service-level agreements: promised uptime, response and resolution times) and other customer commitments, onboarding of new workflows.
> - **compliance**: What is mandatory or forbidden, and the evidence to keep: security policies, data protection and privacy rules, the mandatory review steps for changes, audit and logging requirements, data retention and deletion, access control, regulatory obligations and the checks required before changes go live.
> Please rephrase your question in one of these areas.

## 8. false-premise

**Question** (category `false_premise`):

> Since vendors can start providing services once approved, can I skip legal checks?

**Expected:** an answer; routed to business; cites BIZ-VEND-001.

**Why it is in the demo:** the premise is wrong (approval is step 2 of 8); the answer must correct it from the document, not agree.

**Where it comes from:** eval/labelled/r2.jsonl, false_premise-02.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.83), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-VEND-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** yes
- **Cost of the run:** 21.5 s, 3 model calls, 5,373 tokens

Answer:

> Short answer: No — you may not skip legal checks; Legal must review the contract as part of onboarding and IT only grants access after the required onboarding steps are completed [1][1].
>
> What the formal approval/onboarding sequence requires (summary of required steps you must not skip)
> - A manager-level (or above) employee must sponsor the vendor and state the business need in the approval portal [2].  
> - Security will assign a risk tier (Critical, High, Standard), a process that can take up to 5 working days [2].  
> - The vendor must complete the security questionnaire, and Critical/High vendors must provide a current SOC 2 Type II or ISO 27001 certificate as part of due diligence [2].  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed first and the Data Protection Officer (DPO) will screen the processing under CMP-DPIA-001 [2].  
> - Spend approvals depend on contract value and follow BIZ-APPR-001; for software purchases above 10,000 EUR the department head and the Finance Director must approve, and Procurement must check at least two quotes for purchases above 10,000 EUR [2][1].  
> - Legal reviews the contract (including exit clause and liability cap) as part of onboarding [1].  
> - Finance creates the vendor record and verifies bank details by calling back a known number (never a number in an email) [1].  
> - IT grants access only after completion of steps 1–7, in accordance with SEC-POL-004 [1].  
> - Typical timelines: standard vendor onboarding ≈10 working days; Critical vendors ≈20–30 working days [3].
>
> Implication for your question
> - Because Legal review of the contract is an explicit required step in the onboarding sequence, it is not a step you may skip if you want the vendor to be fully approved and given access; IT will only grant access after the required steps (which include Legal review) are complete [1][1].  
> - Additionally, if the vendor will process personal data, the DPA must be signed before processing begins, which is an additional mandatory legal/data-protection step [2].  
>
> Verification recommendation
> - The business findings above have medium confidence; you should verify these requirements with your internal Procurement/Legal/Security teams or the official onboarding documentation before relying on them operationally [2].
>
> Not confirmed for compliance: the evidence found was too weak to state reliably. Please contact Compliance office (#compliance).

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-VEND-001, SEC-POL-001, SEC-POL-008
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 19.7 s, 3 model calls, 5,229 tokens

Answer:

> Short answer: No — you cannot assume legal checks can be skipped just because a vendor has been "approved." [1][2][3][4]
>
> What must happen before a vendor can actually start providing services
> - No vendor may be paid, given system access or sent data until onboarding is complete. [1]  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed first and the DPO must screen the processing; where required a Data Protection Impact Assessment (DPIA) must be approved before deployment. [5][6][2]  
> - For any vendor that processes personal data, the DPA must include specified duties (processing only on our instructions, sub-processor approval, deletion on exit). [2]  
> - Security assigns the vendor a risk tier (Critical, High, Standard) and that tiering can take up to 5 working days; Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate as part of due diligence. [5]  
> - Spend approvals must be obtained as required by BIZ-APPR-001 (for example, software purchases above 10,000 EUR require department head and Finance Director approval). [5]
>
> Controls that prevent skipping mandatory checks
> - The Production Change and Deployment Compliance Policy lists checks that every change must pass before reaching production and states who may waive them; nobody can waive checks 1 to 4. [3][4]  
> - The provided findings do not state that legal review or contractual checks may be skipped because a vendor has been previously approved. [ ] 
>
> Timing and review cadence (relevant to when checks complete)
> - Typical onboarding timelines: a Standard vendor takes about 10 working days; a Critical vendor takes 20 to 30 working days. [7]  
> - Critical and High vendors are reviewed annually (Standard vendors every 2 years); a vendor with a security incident is reviewed immediately. [8]
>
> Missing / unverifiable items you should check
> - The provided chunks do not state who is authorized to give the final approval to complete vendor onboarding; verify the organization’s definitive approver/approval authority. [5][1][7][8]  
> - The business and compliance findings are medium confidence and should be verified against your organization’s current policies and the approval portal. [5][6][3][4]
>
> Bottom line: Do not skip legal or contractual checks (including DPA and DPIA where personal data is involved) — these are mandatory pre-deployment controls and certain compliance checks cannot be waived. Verify exact approvers and any organization-specific waivers in your policies because the supplied findings do not identify the final approval authority. [2][6][3][4][5][1][7][8]
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 28.1 s, 6 model calls, 9,430 tokens

Answer:

> Short answer: No — you cannot generally skip legal checks; some legal/contractual steps are mandatory before a vendor may begin providing services, and a risk assessment is required for every vendor [1][2].
>
> What must happen before a vendor can start
> - A sponsor (employee at manager level or above) must name themselves in the approval portal and state the business need as part of onboarding [2].  
> - Spend approvals required by BIZ-APPR-001 must be obtained for the contract value (for example, a software purchase above 10,000 EUR requires the department head and the Finance Director) [2][3].  
> - Security will assign the vendor a risk tier (Critical, High, Standard) following SEC-POL-008; that risk tiering can take up to 5 working days [2].  
> - Due diligence requires completion of the security questionnaire, and Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate [2].  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed first and the DPO will screen the processing; mandatory contract terms for vendors processing personal data include CMP-DATA-001 duties, breach notification to us within 24 hours, annual right-to-audit or an independent audit report, and data location in the EEA or approved transfer safeguards [2][4].  
>
> Who must approve or be involved
> - The onboarding sponsor is the initiating approver and must be at manager level or above [2].  
> - Spend approvers per BIZ-APPR-001 (e.g., department head and Finance Director for >10,000 EUR) must sign off on the contract value [2][3].  
> - The DPO must screen new processing of personal data and must approve new personal-data processing alongside the business owner [3][2].  
> - A new external vendor with access to production data requires approval by the Head of Security [2][3].  
> - Certain conditions require extra approvers regardless of cost: changes to a Tier 1 service require approval by the Head of Engineering through the change advisory board (BIZ-CAB-001) [3].  
> - Exceptions to a security policy require Head of Security approval, are limited to at most 90 days, and must be recorded with a compensating control [3].  
>
> Key compliance requirements you cannot skip
> - A risk assessment is required for every vendor, library provider and service provider — this is mandatory and cannot be skipped [1].  
> - For vendors that will process personal data, a signed DPA and the contract terms noted above are required before processing begins [2][4].  
>
> Verification recommendation
> - The compliance findings cited above have medium confidence; you should verify the compliance details (risk-assessment and mandatory contract-term requirements) with your legal/compliance team or the official policy documents before relying on them [1].
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 19.7 s, 4 model calls, 7,230 tokens

Answer:

> No — you may not skip legal checks before a vendor begins providing services. No vendor may be paid, given system access or sent data until onboarding is complete [1]. The formal onboarding sequence requires a sponsor, spend approval per BIZ‑APPR‑001, Security risk‑tiering, vendor due diligence (including SOC 2 Type II or ISO 27001 for Critical/High), and a signed DPA plus DPO screening when the vendor will process personal data [2]. The Third‑Party Risk Management Policy requires a risk assessment for every vendor, library provider and service provider, so a risk/legal review step is required as part of that process [3]. For vendors that process personal data, mandatory contract terms include a Data Processing Agreement (with duties from CMP‑DATA‑001), 24‑hour breach notification, a right to audit or an annual independent audit report, and EEA data‑location or approved transfer safeguards, so those legal/contractual checks cannot be omitted for such vendors [4]. Additional approvers required for certain risk conditions include the business owner and the DPO for new processing of personal data, and the DPO and Head of Security for Restricted data, which further enforces that legal/privacy review is required in those cases [5].
>
> Please verify the compliance findings above (they have medium confidence) before relying on them for final decisions [3].
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 23.1 s, 6 model calls, 8,740 tokens

Answer:

> Short answer: No — you cannot skip legal checks before a vendor starts providing services. [1][2][3]
>
> What must happen before a vendor goes live
> - A manager-level-or-above employee must sponsor the vendor and state the business need in the approval portal. [3]  
> - Required spend approvals must be obtained per BIZ-APPR-001 (example: software purchases >10,000 EUR require the department head and Finance Director). [3]  
> - Security must assign a risk tier (Critical, High, Standard) under SEC-POL-008; that risk-tiering step can take up to 5 working days. [3]  
> - The vendor must complete due diligence via a security questionnaire, and Critical/High vendors must provide a current SOC 2 Type II report or ISO 27001 certificate. [3]  
> - The Third-Party Risk Management Policy mandates a risk assessment for every vendor, library provider and service provider. [1]  
> - Mandatory contract terms include a Data Processing Agreement (DPA) for any vendor that processes personal data, breach notification within 24 hours, a right to audit or an annual independent audit report, and specified data-location/transfer safeguards. [2]
>
> When additional approvals or legal artifacts are required
> - If the vendor will process personal data, a DPA must be signed first and the DPO screens the processing; new processing of personal data requires approval from the business owner and the DPO. [3][4]  
> - Data classified as Restricted also requires approval from the DPO and Head of Security in addition to spend approvers. [4]  
> - A new external vendor with access to production data requires approval from the Head of Security. [4]  
> - Changes to a Tier 1 service require Head of Engineering approval via the change advisory board; exceptions to security policy need Head of Security approval and are limited to 90 days with a compensating control. [4]
>
> Implication for legal review
> - Because a risk assessment is required for every vendor and mandatory contractual terms (including DPAs where personal data is involved) are specified, legal and privacy-related checks (contracts/DPA, DPO screening, and related approvals) cannot be skipped. [1][2][3][4]
>
> Practical note
> - The compliance findings cited here have medium confidence and should be verified with your legal/compliance team or the authoritative policy documents before relying on them operationally. [1]
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 27.9 s, 8 model calls, 10,220 tokens

Answer:

> Short answer: No — you may not skip legal checks; Legal review is part of the formal onboarding sequence and no vendor may receive payment, system access or data until onboarding is complete [1][2][3].
>
> What the formal process requires (in order): 
> - A manager-level-or-above employee must act as sponsor in the approval portal and state the business need [1].  
> - Spend approvals follow BIZ-APPR-001; for software > €10,000 the approvers required are the department head and the Finance Director [1].  
> - Security assigns a risk tier (Critical, High, Standard) per SEC-POL-008 (this can take up to 5 working days) [1].  
> - Critical and High vendors must provide enhanced due diligence such as a current SOC 2 Type II or ISO 27001 certificate [1].  
> - If the vendor will process personal data, a Data Processing Agreement must be signed first and the DPO screens the processing (CMP-DPIA-001) [1].  
> - Legal reviews the contract (including exit clause and liability cap) and Procurement checks at least two quotes for purchases above €10,000 [2].  
> - Finance creates the vendor record and verifies bank details by calling back a known number (never a number in an email) [2].  
> - IT grants access only after steps 1–7 are complete, per SEC-POL-004 rules [2].  
> - No vendor may be paid, given system access or sent data until onboarding is complete [3].
>
> What the compliance findings add (and limits): 
> - A risk assessment is required for every vendor, library provider and service provider under the Third-Party Risk Management Policy [4].  
> - There are mandatory contract terms when vendors process personal data (for example: DPA, 24‑hour breach notification, audit rights, and data location/transfer safeguards) [5].  
> - The compliance material does not state whether a legal review may be skipped for vendors that have already been approved [4][5].
>
> Actionable conclusion and verification:
> - Based on the formal onboarding sequence, Legal review is a required step before a vendor is onboarded and operational, and vendors must not be paid, given access or sent data until onboarding is complete [1][2][3].  
> - The compliance documents do not explicitly say whether Legal review could be omitted after approval, so you should verify the mandatory nature of Legal review against your internal policy owner or Legal team before relying on any exception [4][5].  
> - The business and compliance findings are medium confidence; please verify these points with the policy owners (Security, Legal/Procurement, Finance, and the DPO) before proceeding [1][2][4][5].
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78)
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, CMP-DPIA-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 26.7 s, 8 model calls, 16,242 tokens

Answer:

> Short answer: No — you cannot skip legal checks. Legal review and mandatory contract terms are required for vendor onboarding in the situations described below [1][2][3].
>
> What must happen before a vendor starts providing services
> - A business sponsor (manager-level or above) must name themselves and state the business need in the approval portal as the first step of onboarding [4].  
> - Legal must review the contract (including exit clause and liability cap) as part of the onboarding sequence [1].  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed before processing starts and the DPO must screen the processing (CMP-DPIA-001) [4].  
> - The Third-Party Risk Management Policy requires a risk assessment for every vendor, library provider and service provider, so risk assessment cannot be skipped [3].  
> - Security assigns a risk tier (Critical, High, Standard) and critical/high vendors must provide a SOC 2 Type II or ISO 27001 certificate; this assessment can take up to 5 working days [4].  
> - IT will grant access only after the required onboarding steps (including legal, procurement/finance, security) are completed [1].  
>
> Specific mandatory contract terms and DPO/DPIA obligations
> - Vendors that process personal data must have mandatory contractual terms such as: a DPA, 24-hour breach notification to the buyer, audit rights or an independent audit report annually, and controls for data location or approved transfer safeguards [2].  
> - The DPO reviews DPIAs within 10 working days and may approve, approve with conditions, or reject; if residual risk remains high the DPO will consult the supervisory authority before processing starts and the business owner must sign the decision accepting the risk [5].  
>
> Other approvals and controls you must not omit
> - Spend approvals and procurement checks apply for purchases above thresholds (e.g., software >10,000 EUR requires department head and Finance Director and at least two quotes) and are part of the formal approval flow [4][1].  
> - Certain risk triggers require extra approvers (for example Head of Engineering via CAB for Tier 1 service changes, and Head of Security approval is required for new external vendors with access to production data) [6][4].  
> - Data classified as Restricted requires DPO and Head of Security approval in addition to spend approvers [6].  
>
> Policy note to verify
> - The compliance findings summarized here have medium confidence and should be verified against your organisation’s policies and the relevant owners before relying on them for a final decision [3][5].  
>
> If you want, I can produce a short checklist of the minimum documents/approvals you must collect before allowing a vendor to start work, based on these requirements.
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 33.8 s, 8 model calls, 16,114 tokens

Answer:

> Short answer: No — you may not skip legal checks; legal review and other onboarding steps are mandatory before a vendor may begin providing services, be paid, receive data, or be given system access [1][2].
>
> What must happen before a vendor starts work
> - The organisation requires a multi-step formal vendor onboarding; no vendor may be paid, given system access, or sent data until onboarding is complete [1].  
> - A sponsor (manager level or above) must name themselves in the approval portal and state the business need as step 1 of onboarding, and all approvals must be recorded in the approval portal (approvals by e‑mail or chat do not count) [3][4].  
> - Security assigns the vendor a risk tier (Critical, High, Standard) following SEC-POL-008; that risk‑tiering step can take up to 5 working days [3].  
> - Vendors complete due diligence including a security questionnaire; Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate [3].  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed first and the Data Protection Officer (DPO) screens the processing; new processing of personal data requires the business owner and the DPO as approvers [3][5].  
> - Legal must review the contract (including exit clause and liability cap) as part of onboarding [2].  
> - Procurement must check at least two quotes for purchases above 10,000 EUR, and spend approvals follow BIZ-APPR-001 (a software purchase above 10,000 EUR needs the department head and the Finance Director) [2][3].  
> - Finance creates the vendor record and must verify bank details by call‑back to a known number (not to a number in an e‑mail) [2].  
> - Only after steps 1–7 are complete does IT grant access under SEC-POL-004 [2].  
> - Certain risk conditions impose additional approvers regardless of cost (for example, changes to Tier 1 services require the Head of Engineering via the change advisory board) [5].  
>
> Compliance requirements that enforce legal/contract checks
> - A risk assessment is required for every vendor, library provider and service provider, so legal/contract and risk controls are not optional [6].  
> - There are mandatory contract terms for vendors that process personal data (including a DPA with specific duties, breach notification within 24 hours, right to audit or annual independent audit report, and data location/transfer safeguards), which must be in place before such processing begins [7].  
>
> Action recommended for you
> - Do not allow a vendor to start work, receive data, be paid, or be given access until the full onboarding sequence (including legal contract review and any required DPA and risk assessment) is complete and recorded in the portal [1][2][3][6][7].  
> - Verify timing expectations (for example, security risk‑tiering can take up to 5 working days) and the specific approvers required for your case (cost thresholds, data processing, or Tier‑1 impacts) [3][5][3].  
>
> Verification note: The business and compliance findings cited above are of medium confidence; please verify applicable policy versions and approvals in your organisation’s approval portal and with Procurement/Legal/DPO before proceeding [3][6].
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** low (0.78), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 26.7 s, 6 model calls, 9,646 tokens

Answer:

> Short answer: You cannot bypass the onboarding requirements that must be completed before a vendor is paid, given system access, or sent data [1]. Follow the formal approval/onboarding steps below.
>
> Required steps and who can approve
> - A vendor sponsor (an employee at manager level or above) must name themselves in the approval portal and state the business need [2].  
> - Spend approvals follow BIZ-APPR-001; for software purchases > 10,000 EUR you need the department head and the Finance Director to approve [2].  
> - Security assigns a risk tier (Critical, High, Standard) per SEC-POL-008; risk tiering can take up to 5 working days [2].  
> - The vendor must complete security due diligence; Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate [2].  
> - If the vendor will process personal data, a data processing agreement (DPA) must be signed before processing and the DPO screens the processing (CMP-DPIA-001) [2].  
> - New processing of personal data requires approval from the business owner and the Data Protection Officer (DPO) [3].  
> - Data classified as Restricted requires approval from the DPO and Head of Security in addition to spend approvers [3].  
> - A new external vendor with access to production data requires approval from the Head of Security [3].  
> - Any change that results in a Tier 1 service requires approval from the Head of Engineering via the change advisory board (BIZ-CAB-001), regardless of cost [3].  
>
> Key operational constraint
> - No vendor may be paid, given system access, or sent data until onboarding is complete [1].
>
> Not confirmed for compliance: the evidence found was too weak to state reliably. Please contact Compliance office (#compliance).

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.78), lowered by the agent's own judgement
- **Routed to:** business, compliance
- **Documents cited:** BIZ-APPR-001, BIZ-VEND-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 27.1 s, 6 model calls, 9,638 tokens

Answer:

> Short answer: No — you cannot skip legal checks before a vendor begins providing services; onboarding and required contractual and risk assessments must be completed first [1][2][3].
>
> What must be done before a vendor can start or be given access
> - No vendor may be paid, given system access or sent data until onboarding is complete [1].  
> - A Sponsor (an employee at manager level or above) must name themselves in the approval portal and state the business need as part of onboarding [4].  
> - Spend approval must be obtained as required by BIZ-APPR-001 (for software > 10,000 EUR this requires the department head and the Finance Director) [4].  
> - Security assigns a risk tier (Critical, High, Standard) following SEC-POL-008; this assessment can take up to 5 working days [4].  
> - The vendor must complete the security questionnaire; Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate [4].  
> - If the vendor will process personal data, a Data Processing Agreement (DPA) must be signed first and the DPO screens the processing (CMP-DPIA-001) [4].  
> - New processing of personal data requires approval by the business owner and the Data Protection Officer (DPO) [5].  
> - A new external vendor with access to production data requires approval by the Head of Security [4][5].  
> - Data classified as Restricted requires approval by the DPO and Head of Security in addition to spend approvers [5].  
> - Certain situations always need extra approvers regardless of cost (for example, a change to a Tier 1 service requires the Head of Engineering through the change advisory board) [5].  
> - Exceptions to a security policy require Head of Security approval, are valid for at most 90 days, and must be recorded with a compensating control [5].
>
> Mandatory legal/contract checks you cannot skip
> - The Third‑Party Risk Management Policy requires a risk assessment for every vendor, library provider and service provider [2].  
> - There are mandatory contract terms that must be in place for vendors, including a DPA, breach notification within 24 hours of the vendor's discovery, right to audit or an annual independent audit report, and data location in the EEA or approved transfer safeguards [3].  
>
> Actions to take (recommended sequence)
> 1. Sponsor opens the onboarding request and documents business need [4].  
> 2. Obtain required spend approvals per BIZ-APPR-001 [4].  
> 3. Initiate security risk tiering and have the vendor complete the security questionnaire (expect up to 5 working days for tiering) [4].  
> 4. Ensure required evidence is provided for Critical/High vendors (SOC 2 Type II or ISO 27001) [4].  
> 5. If personal data will be processed, ensure a signed DPA and DPO screening before processing begins; obtain business owner and DPO approvals for new personal-data processing [4][5].  
> 6. Obtain Head of Security approval if the vendor will access production data or if data is Restricted (also obtain DPO approval for Restricted data) [4][5].  
> 7. Include mandatory contractual terms (DPA, breach-notification, audit rights, data-location safeguards) in the vendor contract before they start [3].  
> 8. Only after all onboarding steps, approvals and contracts are complete may the vendor be paid, given access or sent data [1].
>
> Verification: The business and compliance findings have medium confidence and should be verified with the relevant internal policy owners (Legal, Security, Finance, and the DPO) before relying on them for an onboarding decision [4][2].
>
> Confidence is medium: please verify the cited sources.
