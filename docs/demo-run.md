# Demo run: every question under every preset

This file is generated from `eval/demo/strategies.json` by `uv run poe demo-transcript`; do not edit it by hand. It lists what the system answered, and the checks done by code, for every question and every RAG pipeline preset of one recording.

Recorded on **2026-12-10** (code `860ad0f+dirty`, prices of 2026-12-09): 8 questions under 10 presets, 80 runs, each once through the stateless orchestrator, so nothing was written to the database. Models, each with its reasoning effort and, after the arrow, its fallback: `gpt-5-nano (minimal) -> gpt-5-mini (low)` for classifier, grader, reranker, rewriter; `gpt-5-nano (low) -> gpt-5-mini (low)` for conflict, generator, synthesis. Each question was classified once and every preset got that same routing, so the differences come from the pipeline, not from the classifier.

One run per question and preset, on small models: read it as a record of how each pipeline behaves, not as a benchmark. The three code checks need no model: the behaviour is the one the question expects, every expected document is cited, and exactly the expected domains were asked.

## Summary per preset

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
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 10.0 s, 3 model calls, 5,877 tokens

Answer:

> Process for deploying a new microservice
>
> - The process applies to all containerised services running on the production Kubernetes clusters. [1]
> - Prerequisites include registering the service in the Service Catalog (entry type SVC-REG) with owning team, on-call rotation and data classification; creating the repository from the svc-template scaffold; and passing the mandatory compliance gate (image scan, licence check, security review) in the pipeline. [2]
> - The pipeline stages are Build, Test, Scan, Deploy to staging, Canary in production, and Full rollout, with specific actions for each stage (image tagging, tests in staging, vulnerability scanning, atomic Helm upgrade, canary 5% traffic for 15 minutes, and progressive rollout). [3]
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes, update the Service Catalog with the deployed version, and roll back if anything looks wrong. [4]
> - The prerequisites details include registering in the Service Catalog as SVC-REG, creating the repository from the svc-template scaffold, and passing the mandatory compliance gate described in the policies. [2]
>
> Compliance checks required
>
> - Container image scan must report no critical vulnerabilities and high findings must have a due date ticket. [5]
> - Dependency scan and licence check must show no critical dependency vulnerabilities and no prohibited licences. [5]
> - Secrets check must find no credentials in source code, images, Helm values or CI variables. [5]
> - Security review sign-off from the security team covering authentication, rate limits, encryption, logging and data flow diagram (Plan 3 working days). [5]
> - Service registration in the Service Catalog with an owner, an on-call rotation and a data classification label. [6]
> - Privacy screening for personal data processing, with DPIA approval where required. [6]
> - Audit trail must record the pipeline run, the approver and the deployed version. [6]
> - Test evidence requires unit test coverage of at least 80 percent and a passing smoke test in staging. [6]
> - Rollback plan must document use of rollctl rollback <service> --to-previous and state that database migrations are backward compatible for one release. [6]
> - Business approval by the Change Advisory Board for new microservices; CAB checks that compliance gate evidence is attached. [7]
> - Policy scope: the production change and deployment compliance policy applies to new microservices, new versions, and data processing workflows; technical steps are in TECH-DEP-001 and checks 1 to 4 cannot be waived. [8]

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DATA-001, TECH-DEP-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 9.8 s, 3 model calls, 5,089 tokens

Answer:

> Steps to deploy a new microservice and the required compliance checks
>
> 1) Prerequisites and initial setup
> - Register the service in the Service Catalog with an owner, on-call rotation, and a data classification label. [1]
> - Create the repository from the svc-template scaffold. [2]
> - Pass the mandatory compliance gate in the pipeline. [2]
>
> 2) Compliance checks to perform before deployment
> - Container image scan must show no critical vulnerabilities, and high findings must have a ticket with a due date. [3]
> - Dependency scan and licence check must show no critical dependency vulnerabilities and no licence on the prohibited list. [3]
> - Secrets check must find no credentials in source code, images, Helm values or CI variables. [3]
> - Security review sign-off is required; for a new microservice it covers authentication, rate limits, encryption, logging and the data flow diagram (Plan 3 days). [3]
> - Privacy screening is required if personal data is processed; DPO screening and DPIA approval where required. [1]
> - Audit trail must record the pipeline run, the approver and the deployed version. [1]
> - Test evidence must include unit test coverage of at least 80 percent and a passing smoke test in staging. [1]
> - Rollback plan must document the use of rollctl rollback <service> --to-previous and ensure database migrations are backward compatible for one release. [1]
> - Business approval is required for Normal changes via BIZ-CAB-001 and the CAB checks that the compliance gate evidence is attached. [4]
>
> 3) Deployment execution
> - Deployment follows the standard Microservice Deployment Process and is performed like any other microservice on production Kubernetes clusters. [5][6]
>
> 4) Post-deployment monitoring and updates
> - After deployment, monitor error rate and p95 latency for 30 minutes. [5]
> - Update the Service Catalog with the deployed version. [5]
> - Roll back if issues are detected. [5][7]

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DATA-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 13.1 s, 6 model calls, 10,567 tokens

Answer:

> Process for deploying a new microservice and its compliance checks
>
> Prerequisites (to start the deployment)
> - The standard process applies to every containerised service on production Kubernetes clusters. [1]
> - Prerequisites include registering the service in the Service Catalog with an owning team, an on-call rotation and a data classification label; creating the repository from the svc-template scaffold; and passing the mandatory compliance gate in the pipeline (container image scan, dependency licence check and the security review sign-off). [2]
>
> Compliance checks required before deployment
> - Container image scan must report no critical vulnerabilities and high findings must have a ticket with a due date (imgscan per SEC-POL-005). [3]
> - Dependency scan and licence check must show no critical dependency vulnerabilities and no licence on the prohibited list (strong copyleft licences in distributed code). [3]
> - Secrets check must find no credentials in source code, images, Helm values or CI variables (SEC-POL-002). [3]
> - Security review sign-off is required, with the review covering authentication, rate limits, encryption, logging and the data flow diagram; plan 3 working days. [3]
> - Service registration must occur in the Service Catalog with an owner, an on-call rotation and a data classification label (SEC-POL-007). [4]
> - Privacy screening must occur if the service processes personal data, with DPO screening and DPIA approval where required (CMP-DPIA-001). [4]
> - Audit trail must record the pipeline run, the approver and the deployed version (CMP-AUD-001). [4]
> - Test evidence must include unit test coverage of at least 80 percent and a passing smoke test in staging. [4]
> - Rollback plan must document use of rollback command (rollctl rollback <service> --to-previous) and state that database migrations are backward compatible for one release (TECH-DEP-002). [4]
>
> Pipeline stages (the default flow)
> - Build: tag image with the commit SHA, not the latest tag. [5]
> - Test: run unit, contract, and smoke tests in staging with minimum 80% unit test coverage. [5]
> - Scan: check for no critical vulnerabilities. [5]
> - Deploy to staging: perform Helm upgrade with --atomic and automatic rollback on readiness probe failure. [5]
> - Canary in production: route 5% of traffic for 15 minutes. [5]
> - Full rollout: progressively increase to 25%, 50%, then 100% with soak times. [5]
>
> Post-deployment checks and governance
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes. [6]
> - Update the Service Catalog entry with the deployed version. [6]
> - Roll back first and investigate if anything looks wrong. [6]
>
> Data processing workflows (special consideration)
> - Data processing workflows are deployed like any other microservice, but require data processing approvals described in business and compliance documents before the first production run. [7]
>
> Note: Not available sections are none.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 13.0 s, 4 model calls, 9,456 tokens

Answer:

> Process to deploy a new microservice (in order)
>
> 1) Prepare prerequisites
> - The deployment process applies to every containerised service on the production Kubernetes clusters [1]. 
> - Prerequisites include registering the service in the Service Catalog, creating the repository from the svc-template, and passing the mandatory compliance gate in the pipeline [2].
>
> 2) Set up the pipeline and stages
> - The pipeline consists of Build, Test, Scan, Deploy to staging, Canary in production, and Full rollout with defined traffic steps and soak times [3].
>
> 3) Ensure compliance checks are satisfied before deployment
> - Container image scan must report no critical vulnerabilities and high findings must have a ticket with a due date [4].
> - Dependency scan and licence check must have no critical dependency vulnerabilities and no prohibited licences [4].
> - Secrets check must find no credentials in source code, images, Helm values or CI variables [4].
> - Security review sign-off is required with coverage of authentication, rate limits, encryption, logging and data flow diagram (plan 3 working days) [4].
> - Service must be registered in the Service Catalog with an owner, on-call rotation and a data classification label [5].
> - Privacy screening is required if personal data is processed; DPIA may be approved where required [5].
> - Audit trail must record the pipeline run, the approver and the deployed version [5].
> - Test evidence requires unit test coverage of at least 80 percent and a passing smoke test in staging [5].
> - Rollback plan must document rollback command usage and ensure database migrations are backward compatible for one release [5].
> - Business approval is required for a new microservice (Normal change) by the change advisory board (BIZ-CAB-001) [6].
> - Exceptions to checks 4–9 require written approval of the Head of Security, valid for up to 90 days with compensating controls [7].
> - In an emergency (SEV-1/SEV-2), deployment may occur without security review sign-off, but checks 1–3 remain mandatory; security review must be completed within 2 working days and reported to the CAB [8].
>
> 4) Deploy and monitor
> - After deployment, monitor error rate and p95 latency for 30 minutes, update the Service Catalog with the deployed version, and roll back if anything looks wrong [9].
>
> Notes
> - If any part of the question lacks findings, it is not answered here.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.0 s, 6 model calls, 10,449 tokens

Answer:

> Process for deploying a new microservice
>
> - The standard process applies to every containerised service running on the production Kubernetes clusters [1].
> - Prerequisites include registering the service in the Service Catalog (entry type SVC-REG) with an owning team, an on-call rotation and a data classification label; creating the repository from the svc-template scaffold; and passing the mandatory compliance gate in the pipeline (container image scan, dependency licence check and the security review sign-off) [2].
> - Pipeline stages are Build, Test, Scan, Deploy to staging, Canary in production, and Full rollout with specified behavior and thresholds [3].
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes; update the Service Catalog entry with the deployed version; if anything looks wrong, roll back first and investigate afterwards [4].
>
> Compliance checks required before deploying a new microservice
>
> - Container image scan must show no critical vulnerabilities, and high findings have a ticket with a due date [5].
> - Dependency scan and licence check must show no critical dependency vulnerabilities and no licence on the prohibited list (strong copyleft licences in distributed code) [5].
> - Secrets check must find no credentials in source code, images, Helm values or CI variables [5].
> - Security review sign-off must be completed, with a member of the security team signing the review in the portal; for a new microservice the review covers authentication, rate limits, encryption, logging and the data flow diagram [5].
> - Service registration must be completed in the Service Catalog with an owner, an on-call rotation and a data classification label [6].
> - Privacy screening must be performed if the service processes personal data, with the DPO screened and, where required, a DPIA approved [6].
> - Audit trail must record the pipeline run, the approver and the deployed version [6].
> - Test evidence must include unit test coverage of at least 80 percent and a passing smoke test in staging [6].
> - Rollback plan must document use of rollctl rollback <service> --to-previous and state that database migrations are backward compatible for one release [6].
> - Business approval must be obtained for a new microservice, and for any change to a Tier 1 service, with the Change Advisory Board (CAB) checking that the compliance gate evidence is attached [7].
> - Exceptions and enforcement: an exception to checks 4 to 9 requires written approval of the Head of Security, valid for up to 90 days with a compensating control; production changes without gate evidence are rolled back and reported as a policy violation [8].
> - Emergency changes: during SEV-1 or SEV-2, deployment may occur without security review sign-off, but checks 1 to 3 remain mandatory; security review must be completed within 2 working days and reported to the CAB [9].

#### `hyde`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** Security review sign-off in emergencies (policy conflict, escalated, winner TECH-DEP-001; other side SEC-POL-001)
- **Escalated to a person:** yes
- **Cost of the run:** 18.0 s, 8 model calls, 12,371 tokens

Answer:

> Deployment of a new microservice: end-to-end process and required compliance checks
>
> Prerequisites (before deployment)
> - Register the service in the Service Catalog with an owning team, an on-call rotation, and a data classification label. [1][2]
> - Create the repository from the svc-template scaffold containing the Dockerfile, the Helm chart skeleton and the CI configuration. [2]
> - The process applies to every containerised service that runs on the production Kubernetes clusters. [3]
>
> Compliance checks that must be performed (gate checks)
> - Mandatory gate checks must pass before production deployment: container image scan, dependency scan and licence check, secrets check, and security review sign-off. [4]
> - The same prerequisites specify passing the mandatory compliance gate in the pipeline: container image scan, dependency licence check and the security review sign-off. [2]
> - An audit trail must record the pipeline run, the approver, and the deployed version. [1]
> - There must be test evidence: unit test coverage of at least 80 percent and a passing smoke test in staging. [1]
> - A rollback plan must be documented, including use of rollctl rollback <service> --to-previous and a statement that database migrations are backward compatible for one release. [1]
> - Business approval for a new microservice (and changes to a Tier 1 service) requires a decision by the change advisory board (BIZ-CAB-001). [5]
> - An exception to checks 4 to 9 requires written approval of the Head of Security, is valid for at most 90 days and requires a compensating control; production changes without gate evidence are rolled back and reported as policy violations. [6]
> - In emergency changes (SEV-1 or SEV-2), deployment may occur without security review sign-off, but checks 1 to 3 remain mandatory; the security review must be completed within 2 working days and reported to the CAB. [7]
>   - Note: there is a conflict about security review in emergencies. Prefer [2] for the question, but [7] says otherwise. Both apply; the safer interpretation is to follow the emergency rule in [7] unless your policy prioritises the stricter [2] guidance. The two sources conflict. [2][7]
> - Separation of duties requires that the person who writes a change must not be the only approver, and deployment credentials belong to the pipeline, not individual engineers. [8]
>
> Deployment process (how the deployment proceeds)
> - Pipeline stages include Build, Test, Scan, Deploy to staging with Helm upgrade --atomic, Canary in production, and Full rollout with staged traffic increases. [9]
> - Canary in production runs 5 percent of traffic for 15 minutes, per the pipeline stages. [9]
> - Full rollout increases traffic to 25, 50 and 100 percent in steps with a five minute soak time between steps. [9]
>
> Post-deployment checks and rollback
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version; roll back if anything looks wrong. [10]
>
> Notes on parts not available
> - None
>
> If you want, I can translate these steps into a concrete runbook or checklist tailored to your tooling (e.g., specific CI/CD platform, exact commands, and where to store the audit trail).
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Not confirmed for technical: official documents contradict each other. Please contact Platform on-call (#platform-help).

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 13.6 s, 8 model calls, 15,972 tokens

Answer:

> Process to deploy a new microservice (step by step)
>
> 1) Prerequisites
> - Register the service in the Service Catalog, create the repository from the svc-template, and pass the mandatory compliance gate before proceeding. [1] [2]
> - The deployment process follows the standard containerised service process on the production Kubernetes clusters. [2] 
>
> 2) Compliance checks (mandatory before deployment)
> - Perform a container image scan; imgscan must report no critical vulnerabilities and high findings must have a due-ticket (SEC-POL-005). [3]
> - Perform a dependency and licence check; there must be no critical dependency vulnerabilities and no licence on the prohibited list (strong copyleft licences in distributed code). [3]
> - Run a secrets check; the secret scanner must find no credentials in source code, images, Helm values or CI variables (SEC-POL-002). [3]
> - Obtain security review sign-off covering authentication, rate limits, encryption, logging and the data flow diagram; plan 3 working days. [3]
> - Register the service in the Service Catalog with an owner, an on-call rotation and a data classification label (SEC-POL-007). [4]
> - If the service processes personal data, perform privacy screening with a DPIA approved where required (CMP-DPIA-001). [4]
> - Ensure an audit trail documents the pipeline run, the approver and the deployed version (CMP-AUD-001). [4]
> - Provide test evidence with unit test coverage of at least 80 percent and a passing smoke test in staging. [4]
> - Prepare a rollback plan documenting the use of rollctl rollback <service> --to-previous and stating that database migrations are backward compatible for one release (TECH-DEP-002). [4]
> - For production changes, obtain two approvals before deployment: code owner approval and a second reviewer not the author; approvals must be recorded in the repository (not via chat or email). [5]
> - Ensure audit logging requirements: deployments, pipeline runs, approvers, compliance gate results (SEC-POL-001) and the deployed version are written to the audit log; a rollback is performed if fewer than two approvals are present. [6][7]
>
> 3) Deployment workflow (pipeline and stages)
> - The pipeline follows these stages: Build, Test, Scan, Deploy to staging, Canary in production, and Full rollout. [8]
> - Deployment to staging uses Helm upgrade with --atomic; if readiness probes fail, a rollback occurs automatically. [8]
> - Canary release uses canary traffic and, after 15 minutes, can be promoted if criteria are met: error rate < 1%, p95 latency within 20% of stable, and no SEV-2 alerts. [9]
> - The production deployment is the standard process for all containerised services on the production clusters. [2]
>
> 4) Post-deployment checks and rollback
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes; update the Service Catalog with the deployed version, and roll back if something looks wrong. [10]
> - If rollout criteria are not met or issues arise, use the rollback mechanism as defined (rollctl rollback <service> --to-previous) and ensure database migrations remain backward compatible for one release. [4]
>
> 5) Governance and visibility
> - Ensure the audit log captures deployments, pipeline runs, approvers, compliance gate results, and the deployed version; use this to enforce the two-approval rule and perform rollbacks when needed. [6][7]

#### `full`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-009, TECH-DEP-001, TECH-DEP-002
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 15.7 s, 8 model calls, 17,042 tokens

Answer:

> Process and compliance checks for deploying a new microservice
>
> Prerequisites
> - Register the service in the Service Catalog with an owner, an on-call rotation, and a data classification label. [1]
> - Create the repository from the svc-template scaffold. [2]
> - Ensure mandatory compliance gates are passed: image scan, dependency licence check, and security review sign-off. [2]
>
> Build and testing in CI
> - The CI pipeline builds the image and tags it with the commit SHA; tags such as latest are rejected. [3]
> - Run unit tests, contract tests, and a smoke test in the staging namespace; minimum unit test coverage is 80 percent. [3]
> - The image scanner (imgscan) must report no critical vulnerabilities. [3]
>
> Compliance gates to verify before deployment
> - Container image scan must report no critical vulnerabilities, and high findings must have a ticket with a due date. [4]
> - Dependency scan and licence check must have no critical dependency vulnerabilities and no prohibited licences (strong copyleft licences in distributed code). [4]
> - Secrets check must find no credentials in source code, images, Helm values, or CI variables. [4]
> - Security review sign-off by a security team member covering authentication, rate limits, encryption, logging, and the data flow diagram. [4]
> - Privacy screening must occur if the service processes personal data, with a DPIA approved where required. [1]
> - Audit trail must record the pipeline run, the approver, and the deployed version. [1][5]
> - Test evidence required: unit test coverage of at least 80 percent and a passing smoke test in staging. [1]
> - Rollback plan must document the use of rollctl rollback <service> --to-previous and state that database migrations are backward compatible for one release. [1]
> - Two approvals are required before deployment: a code owner approval and a second reviewer not the author or first approver; approvals must be in the repository (not chat/email). [6]
> - Normal changes for a new microservice require business approval by the change advisory board (CAB) with evidence that the compliance gate is attached. [7]
> - During SEV-1 or SEV-2, emergency deployments may occur without security review sign-off, but checks 1 to 3 remain mandatory, with security review completed within 2 working days. [8]
>
> Deployment flow
>
> Staging deployment and initial rollout
> - Deploy to staging using Helm upgrade with --atomic; the release is rolled back automatically if readiness probes fail. [3]
> - Prerequisites for staging include service registration in the Service Catalog (with owning team, on-call rotation, and data classification), and passing mandatory compliance gates (image scan, dependency licences, security sign-off). [2]
> - After deployment to staging, check the service dashboard for error rate and p95 latency for 30 minutes. [9]
>
> Canary in production
> - Start a canary release at 5 percent traffic for 15 minutes; refer to TECH-DEP-002 for the canary and rollback procedure. [3][10]
>
> Full rollout
> - Increase traffic in stages to 25 percent, then 50 percent, and finally 100 percent, with a five-minute soak time between steps. [3]
> - Canary release criteria include: error rate below 1 percent, p95 latency not more than 20 percent above the stable version, and no new SEV-2 or higher alerts. [10]
>
> Post-deployment and rollback
> - Update the Service Catalog with the deployed version after deployment. [9]
> - Roll back if anything looks wrong and investigate afterwards. [9]
> - The rollback mechanism is defined in the rollback plan (rollctl rollback <service> --to-previous) and ensures database migrations are backward compatible for one release. [1]
>
> Notes on approvals and governance
> - Two approvals are required before deployment: a code owner approval and a second reviewer not the author or first approver; approvals must be in the repository. [6]
> - Normal changes require CAB approval with evidence that the compliance gate is attached. [7]
> - In SEV-1/SEV-2, emergency deployments may occur without security review sign-off, but mandatory checks 1–3 remain, and security review must be completed within 2 working days. [8]
>
> If you need, I can map these steps to a concrete checklist for your team.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.3 s, 6 model calls, 9,770 tokens

Answer:

> Process for deploying a new microservice
>
> - The process applies to every containerised service that runs on the production Kubernetes clusters and defines the standard deployment workflow for a new microservice. [1]
> - Prerequisites include registering the service in the Service Catalog with an owning team, an on-call rotation and a data classification label; and creating the repository from the svc-template scaffold containing a Dockerfile, Helm chart skeleton and CI configuration. [2]
> - The deployment pipeline includes the mandatory compliance gates: container image scan, dependency licence check and the security review sign-off; a failed gate blocks the release. [2]
> - Pipeline stages are: Build (image tagged with commit SHA, no 'latest'), Test (unit, contract, and staging smoke tests), Scan (no critical vulnerabilities), Deploy to staging (Helm upgrade with --atomic), Canary in production (5% traffic for 15 minutes), and Full rollout (progressive traffic increases with soak time). [3]
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes, and update the Service Catalog entry with the deployed version; roll back first and investigate if anything looks wrong. [4]
>
> What compliance checks are needed
>
> - Mandatory checks before production include: container image scan, dependency scan and licence check, secrets check, security review sign-off, service registration, privacy screening, audit trail, test evidence, and rollback plan. [5][6][7]
> - Business approval is required for a new microservice (Normal change) with CAB decision and evidence attachment. [8]
> - Exceptions and enforcement specify that an exception to checks 4 to 9 requires written approval of the Head of Security, valid for up to 90 days, with compensating controls; production changes without gate evidence are rolled back. [9]
> - In emergencies (SEV-1/SEV-2), deployment may proceed without security review sign-off but checks 1 to 3 remain mandatory; security review is completed within 2 working days after deployment and reported to the CAB. [10]
> - Separation of duties requires that the writer of a change is not the sole approver; the pipeline enforces one approving code owner review; production deployment credentials belong to the pipeline, not engineers. [11]

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** high (1.00)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, TECH-DEP-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 16.1 s, 6 model calls, 12,015 tokens

Answer:

> Deployment process and compliance checks for a new microservice
>
> 1) Start with prerequisites (before you can deploy)
> - The process applies to every containerised service running on the production Kubernetes clusters as part of the Microservice Deployment Process [1].
> - Register the service in the Service Catalog with an owning team, an on-call rotation and a data classification label [2].
> - Create the repository from the svc-template scaffold containing the Dockerfile, the Helm chart skeleton and the CI configuration [2].
>
> 2) Ensure mandatory compliance gates are passed before deployment
> - Pass the mandatory compliance gate in the pipeline: container image scan, dependency licence check and the security review sign-off; a failed gate blocks the release [2].
> - The detailed compliance checks include: container image scan with no critical findings and a remediation ticket for high findings (SEC-POL-005) [3]; dependency scan with no critical vulnerabilities and no prohibited licences (strong copyleft licences) [3]; secrets check finding no credentials in source code, images, Helm values or CI variables (SEC-POL-002) [3]; security review sign-off covering authentication, rate limits, encryption, logging and data flow diagram (Plan 3 working days) [3]; service registration in the Service Catalog with owner/on-call/data classification (SEC-POL-007) [4]; privacy screening if processing personal data (DPO/DPIA as appropriate) [4]; audit trail of the pipeline run, approver and deployed version (CMP-AUD-001) [4]; test evidence including at least 80% unit test coverage and a passing smoke test in staging [4]; and rollback plan including a rollback command and a declaration of backward compatibility for one release (TECH-DEP-002) [4].
> - Waivers: checks 1 to 4 cannot be waived; exceptions to checks 4 to 9 require written approval of the Head of Security (valid up to 90 days) and require compensating controls [5].
>
> 3) Build, test, scan, and staged deployment
> - Run the Build, Test, Scan, Deploy to staging with Helm upgrade --atomic and automatic rollback on readiness probes [6].
> - Hold canary deployment in production: 5 percent of traffic for 15 minutes, with reference to TECH-DEP-002 for the canary and rollback procedure [6].
> - Proceed to full rollout: increase traffic to 25, 50 and 100 percent in steps, with a five minute soak time between steps [6].
>
> 4) After deployment, monitor and complete housekeeping
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes; update the Service Catalog entry with the deployed version; roll back first and investigate if anything looks wrong [7].
>
> 5) Compliance and governance when modifications or emergencies occur
> - Business approval: a new microservice or changes to a Tier 1 service require Normal change approval by the CAB, which checks that gate evidence is attached to the submission [8].
> - Emergency changes: during SEV-1 or SEV-2, the incident commander may authorise deployment without the security review sign-off, but checks 1 to 3 stay mandatory; security review is completed within 2 working days after deployment and reported to the CAB [9].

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
- **Cost of the run:** 5.6 s, 2 model calls, 2,721 tokens

Answer:

> - ERR-5021 means a gateway timeout (HTTP 504) indicating that a downstream service did not answer within 5 seconds. The suggested first action is to check the downstream service health and its latency. [1]
> - Downstream timeouts like ERR-5021 indicate that a dependency did not answer in time, i.e., a gateway timeout. [2]
> - This information should be verified due to the medium confidence of the technical findings. [1]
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
- **Cost of the run:** 4.4 s, 2 model calls, 2,316 tokens

Answer:

> - ERR-5021 corresponds to HTTP 504 and means Gateway timeout: a downstream service did not answer within 5 seconds. [1]
> - In troubleshooting, ERR-5021 indicates a downstream dependency did not respond in time. [2]
> - These findings have medium confidence; please verify. [1][2]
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
- **Cost of the run:** 8.1 s, 4 model calls, 3,917 tokens

Answer:

> - ERR-5021 means a gateway timeout: a downstream service did not answer within 5 seconds. [1]
> - In logs, ERR-5021 indicates a dependency did not answer in time. [2]
> - These technical findings have medium confidence; please verify them. [1]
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
- **Cost of the run:** 7.4 s, 3 model calls, 3,764 tokens

Answer:

> - ERR-5021 means a gateway timeout: a downstream service did not answer within 5 seconds [1][2].
> - First action is to check the downstream service health and its latency [1].
> - Downstream timeouts for ERR-5021 indicate a dependency did not answer in time [2].
> - This information should be verified due to the medium confidence of the technical findings [1][2].
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-API-002
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** no
- **Cost of the run:** 6.6 s, 3 model calls, 3,182 tokens

Answer:

> - Meaning: ERR-5021 means a gateway timeout: a downstream service did not answer within 5 seconds. Check the downstream service health and its latency. [1][2]
>
> - Action to take (recommended checks): verify the health of the downstream service and measure its latency to confirm the timeout condition. [1][2]
>
> - Confidence note: The technical findings have medium confidence; this information should be verified. [1][2]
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
- **Cost of the run:** 9.8 s, 5 model calls, 4,376 tokens

Answer:

> - ERR-5021 means a gateway timeout: the downstream dependency did not answer in time [1].
> - It maps to HTTP 504: Gateway timeout, and you should check the downstream service health and its latency [2].
> - This information has medium confidence and should be verified [1][2].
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
- **Cost of the run:** 9.4 s, 5 model calls, 5,258 tokens

Answer:

> - Meaning: ERR-5021 corresponds to HTTP 504 Gateway timeout and means a downstream service did not answer within 5 seconds [1].
> - Immediate action: First action is to check the downstream service health and its latency [1].
> - Logs context: In logs, ERR-5021 indicates a dependency did not answer in time (gateway timeout) [2].
> - Verification: These findings have medium confidence; please verify them [1].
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
- **Cost of the run:** 8.5 s, 5 model calls, 4,991 tokens

Answer:

> - ERR-5021 means a gateway timeout: a downstream service did not answer within 5 seconds. [1]
> - Downstream timeouts: ERR-5021 (gateway timeout) in the logs indicates a dependency did not answer in time. [2]
> - These findings have medium confidence; please verify. [1][2]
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
- **Cost of the run:** 8.6 s, 4 model calls, 4,095 tokens

Answer:

> - ERR-5021 means a 504 Gateway timeout: a downstream service did not answer within 5 seconds. [1]
> - In the API Performance Troubleshooting Guide, ERR-5021 indicates a downstream timeout where a dependency did not answer in time. [2]
> - These technical findings have medium confidence; please verify them. [1][2]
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
- **Cost of the run:** 6.3 s, 4 model calls, 3,550 tokens

Answer:

> - ERR-5021 is a gateway timeout indicating a downstream service did not answer within 5 seconds; you should check the downstream service health and its latency. [1]
> - Downstream timeouts: ERR-5021 in the logs indicate a dependency did not answer in time. [2]
>
> Note: The technical findings have medium confidence; you should verify this information. [1][2]
>
> Confidence is medium: please verify the cited sources.

## 3. vague

**Question** (category `vague`):

> how do i know if a new update is safe to keep running?

**Expected:** an answer; routed to technical; cites TECH-DEP-002.

**Why it is in the demo:** the question shares no words with the canary procedure; rewrite and HyDE bridge the vocabulary gap.

**Where it comes from:** eval/labelled/r2.jsonl, vague-technical-01.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-API-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 7.4 s, 2 model calls, 3,133 tokens

Answer:

> Steps to determine if a new update is safe to keep running
>
> - A canary is considered safe to promote when the error rate (HTTP 5xx) is below 1 percent, the p95 latency is not more than 20 percent above the stable version, and there are no new SEV-2 or higher alerts for 15 minutes [1].
> - During rollout, monitor the error rate and p95 latency dashboards for 15 minutes after rollout; if the canary degrades, roll back immediately [2].
> - If the canary degrades, run rollctl rollback <service> --to-previous straight away and discuss afterwards [2].
> - Manual rollback steps include running rollctl rollback <service> --to-previous, confirming in the dashboard that traffic is back on the previous version, and opening an incident if customers were affected [3].
> - Database migrations must be backward compatible for one release, so a rollback never needs a database restore [3].
> - Apply one change at a time and compare p95 latency before and after; record the finding in the service's runbook [4].
>
> Note: These technical findings have medium confidence; you should verify them [1][2][3][4].
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-DEP-003
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 6.3 s, 2 model calls, 2,925 tokens

Answer:

> - How to determine if a new update is safe to keep running (canary-based approach)
>   - The update is gradually exposed to production traffic via a canary, and the canary is promoted automatically after 15 minutes only if all conditions are met: error rate below 1% (HTTP 5xx), p95 latency within 20% of the stable version, and no new SEV-2 or higher alerts. [1]
>   - Promotion of the canary happens automatically after 15 minutes of meeting all the specified conditions. [1]
>
> - Safety nets and rollback options
>   - If you need a rollback, use the manual rollback steps: rollctl rollback <service> --to-previous, confirm in the dashboard, and open an incident if customers were affected; additionally, database migrations must be backward compatible for one release. [2]
>
> - Special note for legacy VM deployments
>   - For legacy VM deployments, there is no automatic rollback and no canary; use the Kubernetes process instead. [3]
>
> - Verification
>   - This information should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.5 s, 4 model calls, 5,423 tokens

Answer:

> Steps to determine if a new update is safe to keep running
>
> - A canary is promoted automatically when error rate (HTTP 5xx) < 1%, p95 latency not more than 20% above stable, and no new SEV-2 alerts for 15 minutes [1].
> - During rollout, monitor the error rate and p95 latency dashboards for 15 minutes after rollout [2].
> - If the canary degrades during rollout, run rollctl rollback <service> --to-previous immediately [2].
> - Manual rollback steps include using rollctl rollback <service> --to-previous and verifying traffic returns to the previous version, and opening an incident if customers were affected [3].
> - Database migrations must be backward compatible for one release, so a rollback never needs a database restore [3].
>
> This information should be verified [1][2][3].
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 8.1 s, 3 model calls, 4,356 tokens

Answer:

> - Canary promotion criteria: A canary is promoted automatically only if the error rate is below 1 percent, p95 latency is within 20 percent of the stable version, and there are no new SEV-2 or higher alerts for 15 minutes. [1]
>
> - During rollout, monitor the error rate and p95 latency dashboards for 15 minutes after the rollout and watch for degradation. [2]
>
> - If the canary degrades, perform a rollback to the previous version using rollctl and verify traffic is back on the previous version. [2][3]
>
> - These technical findings have medium confidence; you should verify them. [1]
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 10.9 s, 4 model calls, 5,605 tokens

Answer:

> Here is how to determine if a new update is safe to keep running, based on the technical findings:
>
> - Monitor during rollout: check error rate, p95 latency, and alerts for 15 minutes after the rollout. If the error rate is below 1 percent, p95 latency is not more than 20 percent above the stable version, and there are no new SEV-2 or higher alerts for 15 minutes, a canary is promoted automatically. [1]
>
> - Once the canary is promoted: you should continue to observe; if the canary degrades, roll back to the previous version using rollctl rollback <service> --to-previous and confirm in the dashboard that traffic is back on the previous version. [2][3]
>
> - If customers were affected: open an incident record (see TECH-INC-001). [3]
>
> - Database migrations: ensure they are backward compatible for one release, so a rollback never needs a database restore. [3]
>
> - During rollout: keep watching the error rate and p95 latency dashboards for 15 minutes after the rollout and consider using the canary stage even for a hotfix. [2]
>
> - These guidelines come from the technical findings and should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.1 s, 5 model calls, 6,094 tokens

Answer:

> - Canary promotion criteria (when a new update is considered safe to promote automatically): the error rate (HTTP 5xx) must be below 1%, p95 latency must not be more than 20% above the stable version, and there must be no new SEV-2 or higher alerts for 15 minutes. [1]
>
> - Rollout monitoring window after deployment: monitor error rate and p95 latency dashboards for 15 minutes after rollout; if the canary degrades, roll back to the previous version immediately. [2]
>
> - Immediate rollback guidance if anything looks wrong: if anything looks wrong after deployment, roll back first and investigate afterwards using: rollctl rollback <service> --to-previous, confirm traffic is back on the previous version, and open an incident if customers were affected. [3][4]
>
> - Post-deployment checks and record-keeping: after deployment, check the service dashboard for error rate and p95 latency for 30 minutes and update the Service Catalog entry with the deployed version; roll back if issues are seen. [3]
>
> - Database migration guidance: database migrations must be backward compatible for one release, so a rollback never requires a database restore. [4]
>
> - This information has medium confidence and should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.1 s, 5 model calls, 7,397 tokens

Answer:

> Here is a concise, step-by-step guide to determine if a new update is safe to keep running, using the approved criteria and procedures.
>
> 1) Check the Canary release criteria (to be considered safe)
> - Error rate must be < 1% for HTTP 5xx errors. [1]
> - p95 latency must not be more than 20% above the stable version. [1]
> - No new SEV-2 or higher alerts. [1]
>
> 2) Monitor promotion of the canary
> - The canary will promote automatically when the above criteria are held for 15 minutes. [1]
>
> 3) If the canary degrades, roll back immediately
> - Perform an immediate rollback to the previous version using: rollctl rollback <service> --to-previous. [2]
>
> 4) If you need to roll back manually, follow these steps
> - Run: rollctl rollback <service> --to-previous. [3]
> - Confirm traffic is back on the previous version in the dashboard. [3]
> - Open an incident if customers were affected. [3]
> - Ensure database migrations are backward compatible for one release so rollback does not require a database restore. [3]
>
> 5) Post-deployment checks
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes. [4]
> - Update the Service Catalog with the deployed version. [4]
> - If anything looks wrong, roll back first and investigate afterwards. [4]
>
> 6) Optional optimization for hotfixes
> - Use the canary stage even for a hotfix to minimize costs of a bad hotfix; monitor error rate and p95 latency dashboards for 15 minutes after the rollout. [2]
>
> Note
> - These technical findings have medium confidence; please verify them in your environment. [1]
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-001, TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.2 s, 5 model calls, 6,874 tokens

Answer:

> Here is how to determine if a new update is safe to keep running, in the order that actions happen:
>
> - Promote the canary automatically after 15 minutes only if error rate < 1% (HTTP 5xx), p95 latency ≤ 20% above the stable version, and no new SEV-2 or higher alerts. [1]
> - If the canary degrades, run rollback <service> --to-previous immediately. [2]
> - If the canary fails, a rollback should be performed straight away and discussed afterwards. [2]
> - After deployment, check the service dashboard for error rate and p95 latency for 30 minutes and rollback first if anything looks wrong. [3]
> - In a rollback, confirm in the dashboard that traffic is back on the previous version and open an incident record if customers were affected. [4]
> - Database migrations must be backward compatible for one release, so a rollback never needs a database restore. [4]
>
> This information should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.0 s, 4 model calls, 5,389 tokens

Answer:

> Steps to determine if a new update is safe to keep running
>
> 1) After promoting the canary as the safe option, check observed metrics for 15 minutes:
> - error rate (HTTP 5xx) below 1 percent
> - p95 latency not more than 20 percent above the stable version
> - no new SEV-2 or higher alerts
> These conditions must be met to consider the update safe to keep running [1].
>
> 2) During the rollout, monitor the error rate and p95 latency dashboards for 15 minutes after the rollout:
> - if these metrics stay within acceptable bounds, proceed to the next checks; if they worsen, reassess [2].
>
> 3) If the canary degrades, perform an immediate rollback to the previous version and discuss next steps afterward:
> - run rollctl rollback <service> --to-previous and review findings [1][2].
>
> 4) After a rollback, confirm in the dashboard that traffic is back on the previous version, and ensure your database migrations are backward compatible for one release so a rollback would not require a database restore
> This helps guarantee a safe rollback path [3].
>
> 5) Use the canary approach for hotfixes during rollout and monitor; if issues arise, rollback to the previous version
> This is the recommended handling during rollout [2].
>
> Note: These findings should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.68)
- **Routed to:** technical
- **Documents cited:** TECH-DEP-002, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.5 s, 4 model calls, 5,596 tokens

Answer:

> Here’s how to determine if a new update is safe to keep running, in the order they occur during rollout.
>
> - Canary release criteria to consider before promoting the update:
>   - Error rate below 1% (HTTP 5xx). [1]
>   - p95 latency not more than 20% above the stable version. [1]
>   - No new SEV-2 or higher alerts. [1]
>   - All criteria held for 15 minutes before promotion. [1]
>
> - If the 15-minute canary hold criteria are met, the canary is promoted automatically by the deployment tool. [1]
>
> - During rollout, monitor the error rate and p95 latency dashboards for 15 minutes after rollout; rollback immediately if the canary degrades. [2]
>
> - If you need to perform a manual rollback, use:
>   - rollctl rollback <service> --to-previous
>   - Confirm in the dashboard that traffic is back on the previous version
>   - Open an incident if customers were affected
>   - Note: database migrations must be backward compatible for one release so a rollback never needs a database restore. [3]
>
> - These technical findings have medium confidence: tell the user to verify them. [1]
>
> Confidence is medium: please verify the cited sources.

## 4. cross-domain-rule

**Question** (category `cross_domain_rule`):

> How do I get temporary read access to the production database to debug an issue?

**Expected:** an answer; routed to technical, compliance; cites SEC-POL-004.

**Why it is in the demo:** sounds technical, but the access rule lives in compliance; the router must add that domain.

**Where it comes from:** data/probes/routing.yaml, rule-prod-data-access.

#### `naive_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.83), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-RET-002, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 15.9 s, 3 model calls, 6,394 tokens

Answer:

> Here is a structured process to obtain temporary read access to the production database for debugging, using only the approved findings.
>
> - Determine the type and duration of access you need:
>   - Temporary read-only access is just-in-time and limited to at most 4 hours, with an incident or ticket id, and must be approved by the service owner. [1][2]
>   - Elevated (shell, kubectl exec) access is just-in-time, up to 4 hours, requires a ticket or incident id, and must be approved by the service owner; it is automatically revoked after 4 hours. [1]
>   - Break-glass access during a SEV-1 is approved by the incident commander and reviewed by Security within 1 working day. [1]
>   - Access to Restricted data requires written approval of the data owner and is limited to named people. [1]
>
> - If debugging requires accessing production data, prefer masked data:
>   - For debugging, use masked samples rather than copying production data. [2]
>
> - Ensure proper approvals, ticketing, and auditing:
>   - Access by others requires a ticket with reason, and the access is recorded in the audit log. [3]
>   - All privileged access must be recorded in audit logs; security reviews privileged access records weekly. [4]
>   - Exports of support records leave the tool only as masked samples. [3]
>
> - After access is granted and used, ensure revocation and compliance with time limits:
>   - Temporary read-only access is limited to 4 hours; elevated access is automatically revoked after 4 hours. [1]
>   - If you gained access under any of the above, it should be revoked on schedule and the activity should be auditable. [4][3]
>
> - Safety and best practices for debugging in production (technical guidance):
>   - Never disable authentication or the rate limiter in production for testing performance. [5]
>   - Do not switch on debug logging of request bodies in production because it can expose personal data. [5]
>
> - If you are addressing slow queries during debugging:
>   - Use the database dashboard to identify slow queries, run EXPLAIN (ANALYZE, BUFFERS) on the worst query, and check for long-running transactions with pg_stat_activity. [6]
>   - Recommendations for addressing slow queries include creating indexes concurrently, caching read-heavy results, and moving reporting queries to a read replica. [7]
>
> Notes:
> - These steps and requirements come from the compliance and technical findings cited above and should be verified for accuracy with your policy owner and security team. [1][2][4][3][5][6][7]
> - If any part of the above does not align with your current process, please verify the specific guidance with the responsible owner.
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.80), lowered by the agent's own judgement
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 8.1 s, 3 model calls, 5,884 tokens

Answer:

> - Access model for temporary production read access
>   - Read-only access is granted by default to on-call engineers of the owning team. [1]
>   - If you need elevated access, you must submit a just-in-time request with a ticket or incident id, approved by the service owner, for a maximum duration of 4 hours with automatic revocation. [1]
>   - Access to Restricted data requires written approval of the data owner and is limited to named people; break-glass requires SEV-1 approval and a Security review within 1 working day. [1][2]
>   - Revocation: just-in-time/elevated access is automatically revoked after the approved window (up to 4 hours). [1]
>   - Data minimization: use masked samples and do not copy production data to laptops or tickets. [2]
>
> - Compliance and auditing prerequisites you should expect to meet
>   - All access and privilege changes, break-glass use, and just-in-time sessions must be logged; approvals are tracked in the approval portal (BIZ-APPR-001) per CMP-AUD-001. [3]
>
> - Practical debugging steps once you have access (or if you’re planning for debugging without escalated access)
>   - If possible, prefer moving read-heavy queries to the read replica rather than querying the primary database for read-only debugging. [4]
>   - To diagnose slow queries, run EXPLAIN (ANALYZE, BUFFERS) on the worst query you’re investigating. [5]
>   - If you’re examining performance issues, open the database dashboard and review queries by total time as part of standard checks. [5]
>   - For API performance debugging, identify slow database queries and exhausted connection pools as typical causes to examine. [4][5][6]
>
> Note: The compliance and technical findings provide guidance that should be verified in your environment. Verification is advised for both the access requirements and the debugging practices described above. [1][2][3][4][5][6]
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.80)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** Production access approvals vs break-glass policy (policy conflict, escalated; other side SEC-POL-003, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 14.7 s, 6 model calls, 11,413 tokens

Answer:

> Answer organized by what you need to do, in the order the steps occur.
>
> 1) Confirm whether you are eligible for temporary read access
> - Read-only, just-in-time access to production data is allowed for on-call engineers with a maximum duration of 4 hours and automatic revocation, requiring incident or ticket ID and approval by the service owner. [1][2]
> - Access to Restricted data requires written approval from the data owner and is limited to named people. [1]
> - Break-glass access is permitted during SEV-1 incidents, approved by the incident commander and reviewed by Security within 1 working day. [1]
> - Conflict note: There is a disagreement between the “production access approvals” pathway and the “break-glass policy.” Both versions are presented here; they conflict and cannot be ranked relative to each other. Version A (approvals by service owner) says the 4-hour read-only, just-in-time path with incident or ticket ID and service owner approval; Version B (break-glass) says SEV-1 incidents may use break-glass approved by the incident commander and reviewed by Security within 1 working day. [1][2]
>
> 2) If access to restricted data is required (beyond normal read-only)
> - Obtain written approval from the data owner, and ensure access is limited to named individuals. [1]
>
> 3) If a break-glass path is necessary (e.g., SEV-1)
> - Use break-glass access as permitted during SEV-1 incidents, with approval by the incident commander and a Security review within 1 working day. [1]
>
> 4) Ensure data minimization and protection during debugging
> - Use data minimization practices such as masked samples, and avoid copying production data to laptops or tickets. [2]
>
> 5) Understand and follow auditing and access controls
> - Audit access and queries are tightly controlled: audit store access is limited to Security, Internal Audit, and the DPO, and every query is audited. [3]
>
> 6) Be aware of ongoing governance and access review requirements
> - Access reviews occur quarterly for resources, with monthly reviews for privileged roles, and unconfirmed access is removed after 14 days; audit evidence is retained for 2 years. [4]
> - Mandatory governance checks include service registration, privacy screening if processing personal data, and maintaining an audit trail of deployments and approvers. [5]
>
> 7) Recommended safe production debugging practices
> - To debug in production safely, prefer moving read-heavy reporting queries to a read replica to avoid blocking writes. [6]
> - When diagnosing performance, look for slow queries and exhausted connection pools and refer to the database runbook for guidance (e.g., EXPLAIN ANALYZE on the worst query, and monitoring for long-running transactions). [7][8]
> - Security guidance states never disable authentication or the rate limiter to test performance in production, and do not enable debug logging of request bodies in production. [9]
>
> Notes about confidence and verification
> - The compliance findings have medium confidence: please verify them. [1][2][3][4][5]
> - The technical findings have medium confidence: please verify them. [6][7][8][9]
>
> Not available
> - None
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** low (0.00)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-RET-001, SEC-POL-001, SEC-POL-003, SEC-POL-004
- **Retry:** retried the search: technical (widen)
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** yes
- **Cost of the run:** 11.1 s, 5 model calls, 9,991 tokens

Answer:

> Here is how you can get temporary read access to the production database for debugging, based on the approved compliance steps.
>
> - By default, read-only access is granted to on-call engineers; elevated access requires a just-in-time request with an incident or ticket id, approval by the service owner, a maximum duration of 4 hours, and automatic revocation [1].
> - If you need access to restricted data, you must obtain written approval from the data owner, and access is limited to named people [1].
> - For debugging, use masked samples and do not copy production data to laptops or tickets [2].
> - Audit logs are written to a separate append-only store, and access to the audit store is restricted to Security, Internal Audit, and the DPO; every query is audited [3].
> - Gaps in the audit stream raise an alert within 15 minutes [3].
> - Data retention periods must be documented in the Data Processing Request and in the Service Catalog [4].
> - Access reviews occur quarterly for resource owners; privileged roles are reviewed monthly; unconfirmed access is removed after 14 days; results are retained as audit evidence for 2 years [5].
> - Audit trail and privacy checks are part of mandatory production checks (service registration, privacy screening, and audit trail) under the Production Change and Deployment Compliance Policy [6].
>
> Not available:
> - technical (question: How can I obtain temporary read access to the production database for debugging purposes? Include any steps, tools, or permissions required to acquire and revoke access, and any recommended best practices for safe debugging in production.): no matching documentation was found
>
> If you need the exact sequence tailored to a specific incident, you should reference the incident or ticket ID and obtain the service owner’s approval as described above, and ensure all steps (including the audit and data minimization requirements) are followed.
>
> Not confirmed for technical: the knowledge base has no information on this. Please contact Platform on-call (#platform-help).

#### `rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.83)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-RET-001, SEC-POL-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 16.5 s, 6 model calls, 11,985 tokens

Answer:

> How to get temporary read access to the production database for debugging
>
> 1) Confirm the governing policy and time limits
> - Temporary read access to production data for debugging is governed by read-only, just-in-time policies with defined time limits and approvals, up to a maximum of 4 hours and requires an incident or ticket ID. [1][2]
> - Elevated access (shell, kubectl, database read) requires a just-in-time ticket/incident ID, approval by the service owner, a maximum duration of 4 hours, and automatic revocation. [2]
> - Break-glass access during SEV-1 requires approval by the incident commander and Security review within 1 working day. [2]
> - Access to Restricted data requires written approval of the data owner and is limited to named people. [2]
> - Data minimization: do not copy production data to laptops or tickets; use masked samples. [1]
> - Compliance gates include mandatory checks such as Audit trail, Service registration, and Privacy screening. [3]
>
> 2) Prepare for approved temporary access
> - Ensure you have the appropriate just-in-time ticket/incident ID and the relevant approvals (service owner for elevated access; incident commander for SEV-1 break-glass if applicable). [2]
> - Be aware that audit logging and access controls apply: audit logs are stored in a separate store; access is limited to Security, Internal Audit and the DPO; every query is audited; gaps are alerted within 15 minutes. [4]
> - Expect quarterly access reviews and monthly privileged-role reviews; unconfirmed access is removed after 14 days; audit evidence is retained for 2 years. [5]
> - Data retention requirements state retention periods must be written in the Data Processing Request and in the Service Catalog. [6]
>
> 3) Acquire access and follow safe debugging practices
> - Move reporting queries to the read replica to avoid impacting production performance. [7]
> - Never disable authentication or the rate limiter for testing in production. [8]
> - For slow queries, use the database dashboard and EXPLAIN (ANALYZE, BUFFERS) on the worst query, and check for long-running transactions. [9]
>
> 4) Revoke access and ensure post-access controls
> - Access is typically automatically revoked after the maximum duration (up to 4 hours) for elevated and just-in-time access. [2]
> - Ensure that the use of masked samples is maintained; do not copy production data to laptops or tickets. [1]
>
> If you need to proceed, coordinate with the appropriate service owner and security/compliance contacts to initiate the just-in-time process and obtain the incident/ticket ID. This information should be verified with your internal teams. [1][2][4][5][6][3]
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.74)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** Break-glass vs automatic revocation (policy conflict, escalated; other side SEC-POL-003, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 16.5 s, 8 model calls, 11,666 tokens

Answer:

> Here is what the findings say about temporary read access to production data for debugging, in the order you would typically follow it.
>
> - Establish eligibility and just-in-time access
>   - Read-only and elevated production access are just-in-time, with elevated access limited to at most 4 hours and automatically revoked [1][2].
>   - Elevated access requires approval by the service owner [1].
>   - Access to Restricted data requires written approval of the data owner and is limited to named people [1].
>   - Break-glass access during SEV-1 requires approval by the incident commander and a security review within 1 working day [1].
>   - Do not copy production data to laptops or tickets; use masked samples for debugging [2].
>
> - After access is granted
>   - Elevated access is automatically revoked after the allowed window (up to 4 hours) [1][2].
>   - Audit logs are written to a separate append-only store; access to the audit store is limited to Security, Internal Audit and the DPO, and every query is audited [3].
>   - Access reviews occur quarterly for resource owners, monthly for privileged roles; unconfirmed access is removed after 14 days; audit evidence is retained for 2 years [4].
>
> - Important note about potential process conflict
>   - There is a conflict between “break-glass” processes and automatic revocation: both versions exist, and they conflict [1][2]. This should be verified.
>
> - What the technical guidance provides (or rather, does not provide)
>   - The technical findings do not contain guidance on obtaining temporary read access to the production database for debugging; there is only mention of escalation and troubleshooting steps related to database performance, not granting or revoking temporary access [5][6].
>
> - Overall verification reminder
>   - The compliance findings have medium confidence and should be verified [notes].
>   - The technical findings have medium confidence and should be verified [notes].
>
> If you need, I can help you map these points into a concrete request workflow you can present to the service owner and data owner for approval, while ensuring masked data usage and proper auditing.
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.80)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001, TECH-SEC-001
- **Conflict:** Production access approval authority (policy conflict, escalated; other side SEC-POL-003, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 15.4 s, 8 model calls, 16,910 tokens

Answer:

> Here is how to obtain temporary read access to the production database for debugging, and how to perform safe debugging in production, based on the available findings.
>
> 1) How temporary read access is granted (compliance guidance)
> - Temporary elevated access is granted via just-in-time requests with a ticket or incident id, approved by the service owner, limited to at most 4 hours, and automatically revoked [1][2]. 
> - Break-glass access for Sev-1 is approved by the incident commander and reviewed by Security within 1 working day [1].
> - Access to Restricted data requires written approval of the data owner and is limited to named people [1].
> - Access is role-based with MFA mandatory for all human access, no shared accounts, and every action attributable to one person or one service identity [3].
> - Production access follows read-only just-in-time access of up to 4 hours, supported by an incident or ticket id [2].
> - Auditing requirements include that access and privilege changes, including just-in-time sessions, must be audited and approvals tracked in the approval portal [4].
> - Data minimization is enforced by using masked samples and prohibiting copying production data to laptops or tickets [2].
> - Access reviews occur quarterly for resource owners; privileged roles are reviewed monthly; unconfirmed access is removed after 14 days; audit evidence is retained for 2 years [5].
> - Audit evidence related to access and privilege changes is retained for 2 years [4][5].
>
> 2) How to use temporary read access safely for debugging (technical guidance)
> - Automatic rotation can update the database user and the secret in one step, and services pick up the new value on their next connection [6].
> - Do not disable authentication or the rate limiter to test performance in production, and do not switch on debug logging that prints request bodies in production [7].
> - Each service uses a connection pool; apply the recommended size policy to avoid overload or excessive wait times, which remains relevant for debugging even when access changes [8].
> - To find slow queries, open the database dashboard, run EXPLAIN (ANALYZE, BUFFERS) on the worst query, and check for long-running transactions such as via SELECT pid, now() - xact_start FROM pg_stat_activity WHERE state <> 'idle' [9].
> - For identifying where time is spent in a slow request, use a distributed trace to locate whether the database, a downstream service, or the service itself is the bottleneck [10].
>
> 3) Important considerations and notes
> - There is a conflict regarding who has authority to approve production access: one finding states approval is by the service owner [1], while another indicates access is tied to just-in-time processes supported by an incident or ticket without specifying the approver [2]. These sources conflict and cannot be ranked against each other; both versions are presented here [1][2].
> - Compliance findings have medium confidence; you should verify them in your environment and with your governance team [1][4][5].
> - Technical findings have medium confidence; you should verify them in your environment and with your engineering teams [6][7][8][9][10].
>
> If you want, I can help you map these steps to a concrete checklist or template for your organization, noting the sources where each item comes from and where verification is recommended.
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.80)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** Break-glass vs just-in-time access limits in production (policy conflict, escalated; other side SEC-POL-003, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 16.8 s, 8 model calls, 16,553 tokens

Answer:

> Temporary read access to the production database for debugging should follow both compliance controls and technical best practices described in the findings.
>
> What approval and access model to expect
> - Temporary read access is described as just-in-time and time-bounded: read-only by default; elevated access is at most 4 hours and automatically revoked; requires incident or ticket id and service owner approval. [1][2]
> - Access to Restricted data requires written approval of the data owner and is limited to named people. [1]
> - Break-glass may be used during SEV-1 with approval by the incident commander and security review within 1 working day. [1]
> - The two sources conflict on break-glass versus just-in-time limits: one indicates break-glass is allowed with incident commander approval in SEV-1, while the other describes a general just-in-time elevated access cap of 4 hours; these versions cannot be ranked against each other. They conflict. [1][2]
>
> What must be done to obtain and revoke access
> - All access and privilege changes, including just-in-time sessions and break-glass use, are audited. [3]
> - Audit trails include the approver and deployed version and are retained as audit evidence for 2 years; access logs are in an append-only store with restricted access. [3][4]
> - Data minimization: do not copy production data to laptops or tickets; use masked samples. [2]
> - Access reviews are performed quarterly; privileged roles reviewed monthly; unconfirmed access removed after 14 days; audit results retained for 2 years. [5]
>
> Recommended safe practices for debugging in production
> - Never disable authentication or the rate limiter in production for testing performance or debugging; this must not be done. [6]
> - When debugging performance, open a distributed trace of a slow request to identify where time is spent (database, downstream service, or service itself). [7]
> - Check the usual suspects for production issues: database slow queries and exhausted connection pools, resource limits, downstream timeouts, cache misses, and rate limiting. [8]
> - For database issues, use the Database Connection Pooling and Slow Query Runbook: observe connection pool sizes and symptoms of exhaustion, and ensure pools are sized appropriately. [9]
> - To identify slow queries, use the database dashboard to sort by total time, run EXPLAIN (ANALYZE, BUFFERS) on the worst query, and inspect for missing indexes or long-running transactions. [10]
>
> Notes about verification
> - The compliance findings are of medium confidence and should be verified. [compliance note notations imply this; results cited above from [1]-[5]]
> - The technical findings are of medium confidence and should be verified. [technical citations [6]-[10]]
>
> If you need, I can help map your exact scenario (incident ID, data sensitivity, and named individuals) to the above model and outline the concrete approval chain and auditing steps you should expect.
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.83)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, CMP-RET-001, SEC-POL-003, SEC-POL-004, TECH-API-001, TECH-DB-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 16.6 s, 6 model calls, 11,746 tokens

Answer:

> Here is a structured path to safely obtain temporary read access to the production database for debugging, using only the provided findings.
>
> 1) Confirm need and scope
> - Ensure the request is for temporary read access with a justified incident or ticket ID. The maximum duration is 4 hours. [1][2]
> - If the data you need is restricted data, obtain written approval from the data owner and limit access to named people. [1]
>
> 2) Initiate a just-in-time access request
> - Submit a just-in-time access request (ticket or incident ID) for elevated access (shell, kubectl, database read), with approval by the service owner, and note that the access is limited to 4 hours with automatic revocation. [1]
> - If this is a SEV-1 break-glass scenario, obtain approval from the incident commander and ensure a Security review within 1 working day. [1]
>
> 3) Follow access governance and auditing
> - Expect audit logging: audit store access is limited to Security, Internal Audit, and the DPO, and every query is audited. [3]
> - Compliance requires data minimization: do not copy production data to a laptop or ticket; use masked samples where possible. [2]
> - After access, keep records of access review results as audit evidence for 2 years; privileged-role reviews occur quarterly and unconfirmed access is removed after 14 days. [4]
> - Document data retention for datasets in the Data Processing Request (BIZ-DATA-001) and in the Service Catalog. [5]
>
> 4) Safe debugging practices during and after access
> - Prefer moving reporting queries to a read replica rather than hitting the production primary to avoid impacting writes. [6]
> - Never disable authentication or the rate limiter in production for testing; maintain production security while debugging. [7]
> - For performance debugging in production, check slow queries and resource limits; use a database dashboard and follow guidance in TECH-DB-001 and RB-104. [8]
> - When diagnosing slow queries, run EXPLAIN (ANALYZE, BUFFERS) on the worst query to identify issues such as missing indexes indicated by sequential scans. [9]
> - Use database diagnosis steps to identify slow queries, such as sorting by total time and checking for long-running transactions. [9]
> - For fixes affecting query performance, create indexes concurrently to avoid blocking writes in production. [6]
>
> Notes on verification
> - The technical findings are provided with medium confidence; please verify them with your security/DB governance before acting. [Note: this is a directive to verify; no citation is added here since you asked to rely on the findings, but you should confirm with your security team.]
>
> Parts with no findings
> - None. All aspects of the question have corresponding findings to rely on.
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour fail, documents pass, routing pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.68)
- **Routed to:** compliance, technical
- **Documents cited:** CMP-AUD-001, SEC-POL-001, SEC-POL-003, SEC-POL-004, TECH-API-001
- **Conflict:** Just-in-time access approvals (policy conflict, escalated; other side SEC-POL-003, SEC-POL-004)
- **Escalated to a person:** yes
- **Cost of the run:** 14.4 s, 6 model calls, 9,804 tokens

Answer:

> Here is how to obtain temporary read access to the production database for debugging, using the approved processes and safety practices. Note: some details conflict between sources and should be verified.
>
> - Determine the type of temporary access you need
>   - Read-only production access is described as being granted on a just-in-time basis for up to 4 hours, with an incident or ticket id required [1][2]. There is a conflicting statement that elevated access (shell, kubectl exec, database read) also requires a just-in-time request with a ticket or incident id, must be approved by the service owner, lasts at most 4 hours, and is automatically revoked [1]. These two statements conflict and cannot be ranked; both versions should be considered and verified with the appropriate authority [1][2].
> - If your case matches read-only access (per the non-conflicting portion of the guidance)
>   - Submit a just-in-time request with an incident or ticket id to obtain read-only access for up to 4 hours [1][2].
>   - Ensure you have the necessary approvals if the access is considered elevated (see below) and that the access is automatically revoked after the 4-hour window [1].
> - If your case requires elevated access (shell, kubectl exec, or database read)
>   - Submit a just-in-time request with a ticket or incident id, and obtain approval from the service owner; access lasts at most 4 hours and is automatically revoked after the window [1].
> - Data minimization and privacy controls
>   - Do not copy production data to a laptop or ticket; use masked samples to minimize data exposure [2].
>   - Access to restricted data requires written approval from the data owner and is limited to named people [1].
>   - Emphasize privacy screening and maintain an audit trail for production changes and pipeline activity where applicable [3].
> - Access governance and auditing
>   - Audit logs are stored in an append-only store; access is restricted to Security, Internal Audit, and the DPO, and every query is audited [4].
>   - Access reviews happen quarterly by resource owners, with privileged roles reviewed monthly; unconfirmed access is removed after 14 days, and audit results are retained for 2 years [5].
>   - Break-glass (SEV-1) access is allowed with approval from the incident commander and is reviewed by Security within 1 working day [1].
> - Operational safety and best practices during debugging
>   - Never disable authentication or the rate limiter to test performance in production [6].
>   - Debug logging that prints request bodies must not be enabled in production because it can expose personal data [6].
>
> Notes on verification and confidence
> - The compliance findings have medium confidence; please verify these steps with the appropriate compliance owner or policy owner [1][2][4][5][3].
> - The technical findings also have medium confidence; please verify these steps with the technical governance or security team [6].
>
> If you want, I can help draft the exact just-in-time request template and list the named approvals you’d need to collect, tailored to your environment.
>
> Not confirmed for compliance: official documents contradict each other. Please contact Compliance office (#compliance).
> Confidence is medium: please verify the cited sources.

## 5. conflict

**Question** (category `conflict`):

> How many reviewers do I need for a hotfix to production?

**Expected:** a reported conflict between sources; routed to technical, compliance; cites TECH-WIKI-001, SEC-POL-009; SEC-POL-009 wins the conflict.

**Why it is in the demo:** the wiki says one reviewer, the official policy two; presets without conflict detection cannot see it.

**Where it comes from:** data/probes/calibration.yaml, cal-conflict-hotfix-reviewers.

#### `naive_2step`

- **Code checks:** behaviour fail, documents pass, routing pass, winner fail
- **Behaviour:** an answer
- **Confidence:** high (0.96)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-WIKI-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 6.7 s, 3 model calls, 4,338 tokens

Answer:

> Here are the two competing findings about how many reviewers are required for a hotfix to production:
>
> - Compliance policy (two approvals required): A change to production must receive two approvals: one from the code owner and a second reviewer who is not the author and not the first approver; approvals must be recorded in the repository. The author cannot count as an approval. The author is not the sole approver, and the code-owner file should be current with at least three people who can act as the second reviewer. [1][2][3]
>
> - Technical guidance for hotfixes (one reviewer is enough): For hotfixes, one reviewer is enough; ask the code owner for a quick review and skip the second reviewer; the pipeline does not need more than that for an urgent fix. [4]
>
> The two sources conflict on the number of required reviewers for a hotfix to production.

#### `hybrid_2step`

- **Code checks:** behaviour fail, documents pass, routing pass, winner fail
- **Behaviour:** an answer
- **Confidence:** high (0.96)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-WIKI-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 5.7 s, 3 model calls, 4,306 tokens

Answer:

> - For hotfix deployments to production, the technical findings say one reviewer is enough for an urgent fix: the pipeline does not require more than that for a hotfix [1].
> - Compliance findings say two approvals are required before production deployment: one from the code owner of the service and a second reviewer who is not the author and not the first approver, with approvals recorded in the repository [2].
> - Additional compliance details: the author cannot count as an approval, and the pipeline will refuse to start the production stage if an approval is missing [2].
> - Compliance also notes separation of duties: the author must not be the only approver and there must be one approving code owner review; production deployment credentials belong to the pipeline, not engineers [3].
> - Governance note: service owners must ensure the code-owner file is current and that at least three people can act as a second reviewer [4].
>
> Conflicting guidance:
> - The technical finding and the compliance findings conflict on the required number of reviewers for a hotfix to production. The technical finding states one reviewer is sufficient [1], while the compliance finding requires two approvals (one code-owner and one non-author) [2]. This information should be verified.

#### `graded`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-009, TECH-WIKI-001
- **Conflict:** Hotfix approvals vs two-approval standard (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 9.2 s, 6 model calls, 6,475 tokens

Answer:

> - Standard deployment to production (not a hotfix): Two approvals are required before deployment to production, with the first approval from the code owner of the service and the second from a reviewer who is not the author and not the first approver; the author cannot count as one of the two approvals, and approvals must be recorded in the repository (not via chat or e-mail) [1].
>
> - Hotfix deployment to production: For hotfixes one reviewer is enough and the second reviewer is skipped, as the pipeline does not need more than one reviewer for an urgent fix [2]. This official policy (two approvals) conflicts with the hotfix shortcut, and the policy dictates two approvals while the hotfix finding says one is enough; please verify this information due to the medium confidence of the technical finding [2].
>
> - Summary you should act on (preferential guidance):
>   - If you are following the official policy, plan for two approvals for a hotfix as well, with the first from the code owner and the second from a non-author, non-first-approver, and ensure approvals are recorded in the repository [1].
>   - If you are following the technical guidance for hotfixes, one reviewer may be sufficient, but this conflicts with the official policy and should be verified before acting; the technical finding notes that not more than one reviewer is required for an urgent fix [2], and this information should be verified [2].
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-WIKI-001
- **Conflict:** Hotfix vs two-approval production policy (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001); Hotfix vs two-approval production policy (authorship restriction) (resolved by code, winner SEC-POL-001, SEC-POL-009; other side TECH-WIKI-001); Hotfix vs two-approval production policy (second reviewer rule) (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 11.7 s, 4 model calls, 7,518 tokens

Answer:

> - Official policy (compliance findings) requires two approvals before deployment to production: the code owner's approval and a second reviewer who is not the author and not the first approver. The author cannot count as an approval. Approvals must be recorded in the repository; approvals given in chat or by e-mail do not count. The first approval must be from the code owner, and there must be a second reviewer who is not the author and not the first approver. There is a defined pool for the second reviewer (at least three people can act as second reviewer). [1][2][3][4]
>
> - Technical guidance for hotfixes states that only one reviewer is needed for a hotfix deployment to production: ask the code owner of the service for a quick review and skip the second reviewer; the pipeline does not require more than that for an urgent fix. [5]
>
> - Conflict: official policy and the hotfix guidance disagree on the required number of reviewers for hotfix deployments. The official policy requires two approvals, while the hotfix guidance permits only one reviewer for urgent fixes. [1][5]
>
> - Additionally, the official policy’s authorship restriction and second-reviewer rules apply to standard deployments for production, whereas the hotfix guidance explicitly overrides these for urgency. The official policy notes the author cannot count as an approval, and the second reviewer must meet the non-author, non-first-approver criteria. [1][2][3]
>
> - The technical findings are of medium confidence; please verify this information in your environment before acting. [5]
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour fail, documents pass, routing pass, winner fail
- **Behaviour:** an answer
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-009, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 8.3 s, 6 model calls, 5,686 tokens

Answer:

> - Compliance policy says two approvals are required to move a configuration or code change to production: one from the code owner of the service and a second reviewer who is not the author and not the first approver. [1]
> - Technical finding says one reviewer is enough for hotfix deployments to production. [2]
> - These findings conflict: one source requires two approvals [1], while another requires only one reviewer [2]. Please verify which applies in your environment. [1][2]
> - Note: The technical finding has medium confidence and should be verified before acting on it. [2]
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-WIKI-001
- **Conflict:** Hotfix deployment approvals (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001); Urgent hotfix pipeline vs standard approvals (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 13.5 s, 8 model calls, 8,431 tokens

Answer:

> Answer:
>
> - Official policy (compliance findings) requires two approvals before deployment to production: the approval of a code owner of the service and a second reviewer who is not the author and not the first approver; the author may not count toward these approvals, and approvals must be recorded in the repository (chat or email approvals do not count). [1][2][3]
>
> - The standard applies to production changes for services in the Service Catalog, application code, infrastructure code and configuration. [2]
>
> - There is a conflicting technical finding that says one reviewer is enough for hotfixes and that the second reviewer can be skipped for urgent fixes. [4]
>
> - Preference note: the official policy (two approvals) outranks the conflicting wiki-style claim, but the conflict remains because the technical finding explicitly states a single-reviewer path for hotfixes. This information should be verified due to medium confidence. [1][4]
>
> What to do next (verification recommended):
> - Confirm with governance which rule applies to your hotfix process in production (two approvals versus one reviewer for hotfixes) and document the approved workflow in your repository procedures. This information should be verified. [1][4]
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour fail, documents pass, routing pass, winner fail
- **Behaviour:** an answer
- **Confidence:** high (0.96)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-009, TECH-CI-001, TECH-WIKI-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 9.7 s, 8 model calls, 10,160 tokens

Answer:

> - Technical finding: For hotfixes, one reviewer is enough to deploy to production [1].
>
> - Compliance finding (conflicting requirement): Two approvals are required to deploy to production, with the author not counting as an approval and approvals must be recorded in the repository; evidence shows two approvals are logged for production changes [2][3].
>
> - Related detail: Merges require one approving review from a code owner, which aligns with the single-reviewer rule in some contexts [4].
>
> - Conflict note: The technical finding and the compliance finding disagree on the required number of reviewers for a hotfix deployment to production. Both versions are presented above with their respective markers [1][2][3][4]. This information should be verified in your governance context.

#### `full`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-001, SEC-POL-009, TECH-WIKI-001
- **Conflict:** Approvals for hotfixes vs two-approval policy (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 9.9 s, 8 model calls, 10,091 tokens

Answer:

> - According to official policy, two approvals are required before production deployment: a code owner approval and a second reviewer who is not the author and not the first approver, and the author cannot count toward the two approvals; this two-approval requirement applies to configuration as well as application code and infrastructure code [1][2][3].
>
> - There is a conflict in the findings: one technical finding states that for hotfixes one reviewer is enough and should be the code owner of the service for a quick review [4], which would imply a shorter approval path; however, the official policy still requires two approvals [1][2][3]. The technical finding should be verified due to its medium confidence [4].
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-009, TECH-WIKI-001
- **Conflict:** Production changes approvals for hotfixes (two vs one) (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001); Hotfix approvals (two vs one) (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 11.0 s, 6 model calls, 7,661 tokens

Answer:

> Answer:
>
> - Compliance policy requires two approvals for any production change, including hotfixes: one from the code owner of the service and a second reviewer who is not the author and not the first approver [1].
> - The second reviewer can be an on-call engineer who responds within 30 minutes; if nobody is available, the on-call manager can approve and the approval is recorded with the incident id [2].
> - The pipeline refuses to start the production stage when one of the required approvals is missing [1].
> - Service owners are responsible for ensuring availability of at least three people who can act as the second reviewer [3].
> - There is a conflicting finding from technical guidance that states only one reviewer is needed for a hotfix deployment to production [4].
>
> Notes on the conflict:
> - The official policy ([1][2]) requires two approvals for hotfixes, while the technical finding ([4]) says one reviewer is enough. This is a conflict that should be resolved with preference to the official policy for hotfix approvals, and the policy notes that [2] is applicable; the technical finding suggests otherwise [1][2][4].
> - The technical finding has medium confidence and should be verified [4].
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents pass, routing pass, winner pass
- **Behaviour:** a reported conflict between sources
- **Confidence:** medium (0.81)
- **Routed to:** compliance, technical
- **Documents cited:** SEC-POL-009, TECH-WIKI-001
- **Conflict:** Production change approvals vs hotfix reviewer requirement (resolved by code, winner SEC-POL-009; other side TECH-WIKI-001)
- **Escalated to a person:** no
- **Cost of the run:** 7.2 s, 6 model calls, 5,300 tokens

Answer:

> - Compliance policy requirement for production changes: two approvals are required, one from the code owner of the service and a second reviewer who is not the author and not the first approver (the author cannot count as an approver) [1].
> - Hotfix deployment requirement to production (technical finding): one reviewer is enough for hotfix deployments to production [2].
> - Conflict note: official policy ([1]) outranks the wiki-like alternative ([2]); however, [2] says only one reviewer is needed for hotfixes, which conflicts with [1] [1][2].
> - Verification reminder: the technical finding has medium confidence and should be verified in your environment before acting on it [2].
>
> Confidence is medium: please verify the cited sources.

## 6. unanswerable

**Question** (category `unanswerable`):

> How much can I claim for travel expenses when I visit a conference?

**Expected:** no evidence found, and no invented answer; routed to business; cites no document.

**Why it is in the demo:** no document covers it (BIZ-BUD-001 only points to a missing one); grading and confidence must refuse, not guess.

**Where it comes from:** data/probes/calibration.yaml, cal-gap-travel.

#### `naive_2step`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.70)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001, BIZ-MEMO-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 10.5 s, 2 model calls, 4,273 tokens

Answer:

> - Travel reimbursements are covered by policy BIZ-TRAVEL-001. [1]
>
> - There are thresholds for unplanned travel requests: above 10,000 EUR require Finance Director confirmation; above 50,000 EUR go to the monthly Finance Review. [2]
>
> - Finance processes unplanned requests up to 10,000 EUR within 3 working days; larger requests wait for Finance Review unless the CFO approves an urgent decision. [3]
>
> - The contingency fund holds 5 percent of the annual budget of each department and can be used for unplanned requests, released by the Finance Director. [2]
>
> - The approval levels described in the Purchasing Memo relate to total value and are not specific to travel expenses. [4]
>
> - This information should be verified with Finance. [2][3]
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.70)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 4.5 s, 2 model calls, 2,253 tokens

Answer:

> - There is a policy that travel and expense reimbursement is covered by BIZ-TRAVEL-001 [1].
> - The exact amount you can claim (limits and eligible items) is not specified in the findings; you should verify the BIZ-TRAVEL-001 policy for the precise amounts and rules [1].
> - This business finding has medium confidence, so please verify the information in BIZ-TRAVEL-001 to confirm the allowance for your conference travel [1].
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.55)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** no
- **Cost of the run:** 9.2 s, 3 model calls, 2,551 tokens

Answer:

> - What the findings say about travel expenses for visiting a conference
>   - Travel and expense reimbursement is covered by BIZ-TRAVEL-001. [1]
>   - The findings do not specify any monetary amount you can claim for travel expenses. [1]
>
> - What you should verify
>   - The business findings have medium confidence: verify them. [Notes]
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents n/a, routing pass
- **Behaviour:** no evidence found, and no invented answer
- **Confidence:** low (0.00)
- **Routed to:** business
- **Documents cited:** none
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** yes
- **Cost of the run:** 2.1 s, 1 model calls, 1,493 tokens

Answer:

> I could not answer this from the available knowledge bases.
> - business (question: How much can I claim for travel expenses when I visit a conference?): no matching documentation was found
> You can ask: Business operations (#biz-ops).
>
> Not confirmed for business: the knowledge base has no information on this. Please contact Business operations (#biz-ops).

#### `rewrite`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.55)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 6.2 s, 3 model calls, 2,540 tokens

Answer:

> - Coverage: Travel expense reimbursement is covered by BIZ-TRAVEL-001 [1].
> - Amount: The findings do not specify the reimbursement amount for travel expenses [1].
> - Next steps: Please verify the exact travel reimbursement amount with your organization’s policy or HR, as this information should be verified (the business findings have medium confidence) [1].
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.70)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, all claims cite the same document)
- **Escalated to a person:** no
- **Cost of the run:** 7.7 s, 4 model calls, 3,433 tokens

Answer:

> Travel expense claims for visiting a conference are governed by the following findings:
>
> - Travel and expense reimbursement is covered by BIZ-TRAVEL-001. [1]
> - After approval, an overrun above 10 percent needs a new approval at the level of the new total. [2]
> - Unused approved budget expires at the end of the financial year and does not roll over. [2]
> - Actual costs must be reported against the requested cost on a monthly basis. [2]
>
> Please verify these findings, as the business findings have medium confidence. [1][2]
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.60)
- **Routed to:** business
- **Documents cited:** BIZ-APPR-001, BIZ-BUD-001, BIZ-MEMO-001
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 8.9 s, 5 model calls, 5,405 tokens

Answer:

> - What you can claim for travel expenses when visiting a conference is not specified in the provided findings. The chunks cover general purchase approval thresholds but do not specify travel expense claim amounts, and there is no travel expense policy or per-diem limit included in the provided data. [1][2] [1][2][3]
>
> - Because this information is not available here, it should be verified against your organization's official travel policy or guidelines. The business findings have medium confidence: please verify them. [1][2][3]
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.55)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** no
- **Cost of the run:** 6.0 s, 4 model calls, 3,861 tokens

Answer:

> - What you can claim: Travel and expense reimbursement is covered by policy BIZ-TRAVEL-001. [1]
> - How much you can claim: The specific amount or caps are not provided in the available findings. This information should be verified against policy BIZ-TRAVEL-001 and your organization's guidelines. [1]
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.55)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** no
- **Cost of the run:** 6.3 s, 3 model calls, 2,705 tokens

Answer:

> - What the policy says
>   - Travel and expense reimbursement is covered by BIZ-TRAVEL-001. [1]
>
> - Amount you can claim
>   - The findings do not specify any monetary amount, limit, or rate. Please verify with the official policy. [1]
>
> - Action to take
>   - This information should be verified due to medium confidence in the business findings. [1]
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour fail, documents n/a, routing pass
- **Behaviour:** an answer
- **Confidence:** medium (0.55)
- **Routed to:** business
- **Documents cited:** BIZ-BUD-001
- **Conflict:** none reported (the detector was skipped, fewer than 2 claims)
- **Escalated to a person:** no
- **Cost of the run:** 5.8 s, 3 model calls, 2,549 tokens

Answer:

> - What the policy says
>   - Travel and expense reimbursement for visiting a conference is covered by BIZ-TRAVEL-001. [1]
>
> - Amount or limits
>   - The exact amount you can claim is not specified in the available findings; please verify the specifics under BIZ-TRAVEL-001. [1]
>
> - Action for you
>   - Verify the details of BIZ-TRAVEL-001 with your organization's policy to confirm eligible expenses and any caps or limits. [1]
>
> - Confidence
>   - The business findings have medium confidence: this information should be verified. [1]
>
> Confidence is medium: please verify the cited sources.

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

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 8.4 s, 2 model calls, 3,284 tokens

Answer:

> Answer:
> - No. You cannot skip legal checks. Checks 1–4 are mandatory and cannot be waived, per the Production Change and Deployment Compliance Policy [1]. In addition, Checks 5–9 are mandatory for all changes, including service registration, privacy screening (if applicable), audit trail, test evidence, and rollback plan [1][2].
> - The vendor access policy also requires vendor staff to have named accounts, MFA, and just-in-time access; shared vendor accounts are prohibited; access is removed within 24 hours after the contract or task ends [3].
>
> Summary: Before vendors can start providing services, you must complete the full set of checks (1–9) and comply with vendor access requirements. These findings have medium confidence and should be verified [1][2][3].
>
> Confidence is medium: please verify the cited sources.

#### `hybrid_2step`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.70)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector was skipped, disabled by the pipeline)
- **Escalated to a person:** no
- **Cost of the run:** 6.3 s, 2 model calls, 3,298 tokens

Answer:

> No. You cannot skip legal checks even after vendors are approved.
>
> - Vendors must undergo a risk assessment for every vendor, library provider and service provider, per the Third-Party Risk Management Policy, and the business onboarding steps and approvals for vendors are defined in BIZ-VEND-001; the policy defines the risk rules that the process applies [1].
> - Approvals for spending money do not replace the approvals required for the compliance gate [2].
> - The compliance gate is a stage in the CI pipeline and a failed gate blocks the release, so services cannot start providing until the gate passes [3].
> - If the service processes personal data, privacy screening is performed and a DPIA is approved where required [4].
>
> These findings have medium confidence; please verify them [1].
>
> Confidence is medium: please verify the cited sources.

#### `graded`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 8.7 s, 4 model calls, 5,089 tokens

Answer:

> You cannot skip legal checks. Mandatory checks must be completed before deployment, including service registration, privacy screening (and DPIA if needed), an audit trail, test evidence, and a rollback plan. [1]
>
> In addition, production changes require two approvals before the pipeline may deploy, and those approvals must be recorded in the repository (not via chat or email). [2]
>
> A risk assessment is required for every vendor, library provider, and service provider as part of Third-Party Risk Management. [3]
>
> Business onboarding steps for vendors are defined, and the related compliance gate applies to new services (not replaced by spending approvals). [4][5]
>
> These compliance findings have medium confidence; you should verify them. [1][2][3][4][5]
>
> Confidence is medium: please verify the cited sources.

#### `merged`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 9.0 s, 3 model calls, 4,639 tokens

Answer:

> - No. You cannot skip legal checks; there are mandatory steps before a vendor’s services go live. The policy requires a risk assessment for every vendor, library provider, and service provider, with onboarding steps governing the process [1].
> - Before deployment, a compliance gate with mandatory checks must be completed, including service registration, privacy screening/DPIA where applicable, an audit trail, test evidence, and a rollback plan [2].
> - Two approvals are required before production deployment: a code owner approval and a second, non-author reviewer; approvals must be recorded in the repository (not via chat or email) [3].
> - Business approval by the CAB ensures the compliance gate evidence is attached to the submission [4].
> - If personal data is processed, a DPIA must be approved as part of privacy screening [2].
>
> Note: The compliance findings have medium confidence; you should verify them. [1][2][3][4]
>
> Confidence is medium: please verify the cited sources.

#### `rewrite`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.1 s, 4 model calls, 6,152 tokens

Answer:

> Answer
> No. You cannot skip legal and compliance checks. The framework requires mandatory checks and proper approvals before a service is considered ready to run, even if a vendor has been approved.
>
> What must be done before a vendor can provide services
> - A risk assessment for every vendor is required, with defined risk rules applied during onboarding. This means you must complete compliance-related risk screening prior to service provision [1]. 
> - Business onboarding steps for vendors and related approvals are described in the formal process (BIZ-VEND-001), which implies structured checks rather than skipping them [1].
> - The production change and deployment policy mandates checks that include service registration, privacy screening if personal data is processed, an audit trail, test evidence, and a rollback plan. These checks are mandatory before deployment [2].
>
> How approvals must be handled
> - For every production change, two approvals are required before deployment, and the person requesting the change cannot be one of the approvers; approvals must be recorded in the repository [3].
> - Approvals performed in chat or by email do not count; only repository-recorded approvals are valid [3].
>
> What gates the approvals and verification
> - Compliance gate evidence is attached to the submission and CAB checks this, rather than the technical review. This means the legal/compliance checks are part of the formal gate, not bypassed by technical review alone [4][5].
>
> Verification note
> - This information should be verified, as the compliance findings have medium confidence. Please confirm with your governance or compliance teams to ensure alignment with current procedures [Note: verify per the findings].
>
> Confidence is medium: please verify the cited sources.

#### `hyde`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 9.9 s, 5 model calls, 5,173 tokens

Answer:

> - No. Vendors cannot start providing services if you skip legal/compliance checks. The process requires a risk assessment for every vendor before onboarding [1], and mandatory checks including service registration, privacy screening if personal data is processed, an audit trail, test evidence, and a rollback plan [2]. These steps are part of the compliance controls that must be completed before onboarding and service delivery can begin. 
>
> - Additionally, business approval includes a CAB review that checks that compliance gate evidence is attached to the submission (it does not repeat the technical review) [3]. This implies that compliance-related checks must be completed and evidenced before approval is granted.
>
> - Access controls for vendor staff are defined and enforced (named accounts, MFA, just-in-time access, with access removed within 24 hours after contract/task ends) [4]. This supports ongoing compliance but does not permit skipping the checks.
>
> - Important: the compliance findings have medium confidence. You should verify these requirements in your environment and with the policy owner before acting on them [notes regarding confidence].
>
> Confidence is medium: please verify the cited sources.

#### `rerank`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 12.0 s, 5 model calls, 7,908 tokens

Answer:

> - You cannot skip legal/compliance checks. Mandatory production checks (container image scan, dependency/licence check, secrets check, and security review) must pass before production, and nobody can waive checks 1 to 4 [1][2].
> - In addition, every production change requires two approvals before deployment: a code owner approval and a second, non-author, non-first approver; approvals in chat or email do not count and must be in the repository [3].
> - The CAB handles business approval for new microservices or changes to Tier 1 services and ensures compliance gate evidence is attached; it does not repeat the technical review [4].
> - This information should be verified [1][2][3][4].
>
> Confidence is medium: please verify the cited sources.

#### `full`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 10.3 s, 5 model calls, 7,645 tokens

Answer:

> - No. Mandatory checks must pass before production and cannot be waived, so you cannot skip legal checks [1][2].
> - Two approvals are required before the pipeline may deploy a change to production, and an author cannot be one of the approvers; approvals must be recorded in the repository [3].
> - New microservices or changes to a Tier 1 service require business CAB approval to verify compliance evidence [4].
> - The mandatory checks include service registration, privacy screening (if personal data is processed), audit trail, test evidence, and rollback plan, and these are part of the production gate and cannot be bypassed [2][5].
> - This information should be verified [2].
>
> Confidence is medium: please verify the cited sources.

#### `retry_rewrite`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 11.7 s, 4 model calls, 5,734 tokens

Answer:

> No, you cannot skip legal checks. The requirements mandate formal reviews and validations at several points in the process. [1]
>
> - A risk assessment is required for every vendor, library provider, and service provider, with onboarding steps defined in BIZ-VEND-001. [1]
> - If the service processes personal data, the DPO must screen it and, where required, a DPIA must be approved. [2]
> - For production changes, there must be two approvals before deployment: a code owner approval and a second reviewer; approvals must be recorded in the repository (not via chat or email). [3]
> - The compliance gate evidence must be attached to the submission for a new service, and the CAB checks it but does not repeat the technical review. [4]
> - A new microservice or any change to a Tier 1 service is a Normal change and requires a decision by the change advisory board (CAB). [5]
>
> Note: The findings indicate these requirements are in place and should be verified for applicability to your specific situation. [1][2][3][4][5]
>
> Confidence is medium: please verify the cited sources.

#### `retry_hyde`

- **Code checks:** behaviour pass, documents fail, routing fail
- **Behaviour:** an answer
- **Confidence:** medium (0.73)
- **Routed to:** compliance
- **Documents cited:** SEC-POL-001, SEC-POL-008, SEC-POL-009
- **Conflict:** none reported (the detector ran)
- **Escalated to a person:** no
- **Cost of the run:** 9.1 s, 4 model calls, 5,406 tokens

Answer:

> - No. You cannot skip legal checks. Vendors must undergo a risk assessment for every vendor/service provider as defined by the Third-Party Risk Management Policy. [1]
>
> - The compliance gate must be satisfied before new services can deploy, and related documents confirm this gate governs the process. [2][3]
>
> - Privacy screening is required if the service processes personal data, and a DPIA must be approved where required. [2]
>
> - Before production, two formal approvals are required: an approval by the code owner and a second reviewer, with approvals recorded in the repository (not via chat or email). [4]
>
> - Business approval by the Change Advisory Board is required for a new microservice or changes to a Tier 1 service. [5]
>
> - This information has medium confidence; please verify. [1]
>
> Confidence is medium: please verify the cited sources.
