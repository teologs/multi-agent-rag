---
doc_id: SEC-POL-001
title: Production Change and Deployment Compliance Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-03-01
---
# Production Change and Deployment Compliance Policy

This policy lists the compliance checks that every change must pass before it reaches production on the Acme Platform. It applies to new microservices, new versions of existing services and data processing workflows. The technical steps of the pipeline are in TECH-DEP-001; this policy defines which checks are mandatory and who may waive them (nobody can waive checks 1 to 4).

## Mandatory checks (the compliance gate)
The compliance gate is a stage of the CI pipeline (TECH-CI-001). A failed gate blocks the release.

1. **Container image scan**: `imgscan` reports no critical vulnerabilities, and high findings have a ticket with a due date (SEC-POL-005).
2. **Dependency scan and licence check**: no critical dependency vulnerabilities and no licence on the prohibited list (strong copyleft licences in distributed code).
3. **Secrets check**: the secret scanner finds no credentials in source code, images, Helm values or CI variables (SEC-POL-002).
4. **Security review sign-off**: a member of the security team signs the review in the portal. For a new microservice the review covers authentication, rate limits (SEC-POL-003), encryption (SEC-POL-007), logging and the data flow diagram. Plan 3 working days.
5. **Service registration**: the service is registered in the Service Catalog with an owner, an on-call rotation and a data classification label (SEC-POL-007).
6. **Privacy screening**: if the service processes personal data, the DPO has screened it and, where required, a DPIA is approved (CMP-DPIA-001).
7. **Audit trail**: the pipeline run, the approver and the deployed version are recorded (CMP-AUD-001).
8. **Test evidence**: unit test coverage of at least 80 percent and a passing smoke test in `staging`.
9. **Rollback plan**: documented use of `rollctl rollback <service> --to-previous` and a statement that database migrations are backward compatible for one release (TECH-DEP-002).

## Business approval
A new microservice, and any change to a Tier 1 service, is a Normal change that needs a decision of the change advisory board (BIZ-CAB-001). The CAB checks that the compliance gate evidence is attached to the submission; it does not repeat the technical review.

## Separation of duties
The person who writes a change must not be the only approver of the same change. The pipeline enforces one approving code owner review. Production deployment credentials belong to the pipeline, not to engineers (SEC-POL-004).

## Emergency changes
During a SEV-1 or SEV-2 (TECH-INC-001), the incident commander may authorise a deployment without the security review sign-off, but checks 1 to 3 stay mandatory. The security review is completed within 2 working days after the deployment, and the change is reported to the CAB at its next meeting.

## Exceptions and enforcement
An exception to checks 4 to 9 needs written approval of the Head of Security, is valid for at most 90 days and requires a compensating control. Changes found in production without evidence of the gate are rolled back and reported as a policy violation.
