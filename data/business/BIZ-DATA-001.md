---
doc_id: BIZ-DATA-001
title: Business Owner Sign-off for New Data Processing Workflows
domain: business
version: 1
authority: official
effective_date: 2025-04-20
---
# Business Owner Sign-off for New Data Processing Workflows

This document answers the question "which business approvals do we need before a new data processing workflow can run in production?". A data processing workflow is a batch or streaming pipeline that ingests, transforms or publishes data, as described in TECH-DATA-001. The rules here apply to every **new** workflow. For changes to a workflow that already runs, see BIZ-DATA-002.

## Roles
- **Business owner**: a director or above who needs the result of the workflow and accepts accountability for the data use. Engineers cannot be the business owner of their own workflow.
- **Workflow owner**: the engineering team lead who builds and runs it.
- **Data Protection Officer (DPO)**: reviews privacy risk.
- **Head of Security**: reviews security risk for Restricted data.

## Approval chain
Complete the steps in order; each has a named approver.
1. **Intake** (BIZ-INTAKE-001). The request is flagged "data processing". Outcome: accepted by the Portfolio Board.
2. **Data Processing Request (DPR)**. The workflow owner fills in the DPR in the portal: purpose, data categories, data classification (SEC-POL-007), systems, recipients, retention (CMP-RET-001) and the fields marked `pii: true` in `workflow.yaml`.
3. **Business owner sign-off**. The business owner confirms that the purpose is legitimate and necessary, that the data is minimal, and that the stated retention is acceptable. Target: 3 working days.
4. **Privacy screening and DPIA**. The DPO screens the DPR. If it involves personal data at scale, special categories, profiling or new technology, a Data Protection Impact Assessment is required under CMP-DPIA-001 before the first production run. The DPO answers a screening in 5 working days and a full DPIA in 10 working days.
5. **Security review**. The security review sign-off of SEC-POL-001 covers access, encryption and logging. Restricted data also needs the Head of Security.
6. **Spend approval**, if the workflow costs money, under BIZ-APPR-001.
7. **CAB**. The first production deployment is a Normal change (BIZ-CAB-001).

## Summary of who signs
| Situation | Signatures |
|-----------|------------|
| No personal data, Internal data | Business owner, CAB |
| Personal data, low risk | Business owner, DPO, security review, CAB |
| Personal data, high risk or Restricted data | Business owner, DPO (with DPIA), Head of Security, CAB |

## Elapsed time
Plan 15 to 25 working days from intake to the first production run for a workflow with personal data, mostly the DPIA. Technical build can run in parallel, but nothing may process production personal data until step 7 is done.

## Records
The DPR, the sign-offs and the DPIA reference are stored in the processing register for the life of the workflow plus 3 years.
