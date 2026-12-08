---
doc_id: SEC-POL-009
title: Production Change Approval Standard
domain: compliance
version: 1
authority: official
effective_date: 2025-05-01
---
# Production Change Approval Standard

This standard says how many people must approve a change before it reaches production. It supplements the compliance gate of SEC-POL-001 and applies to every service in the Service Catalog, to application code, infrastructure code and configuration.

## Rule
Every change to production needs **two approvals** before the pipeline may deploy it:
1. the approval of a code owner of the service, as required by SEC-POL-001; and
2. the approval of a second reviewer who is not the author and who is not the first approver.

The author of a change can never count as one of the two approvals. The pipeline checks both approvals and refuses to start the production stage when one is missing. An approval given in chat or by e-mail does not count; only an approval recorded in the repository does.

## Hotfixes and urgent changes
There is no shortcut for urgent changes. A hotfix needs the same two approvals as any other production change. What may be shortened is the waiting time: the second reviewer can be any engineer of the platform on-call rotation, who is expected to answer within 30 minutes. If nobody is available, the on-call manager approves as second reviewer and the approval is recorded with the incident id.

## Exceptions
An exception to the two-approval rule needs the written approval of the Head of Security, is valid for at most 90 days and requires a compensating control, such as pair programming with recorded evidence. Exceptions are listed in the exception register and reviewed every month (SEC-POL-001).

## Evidence
Both approvals, the commit SHA and the deployment time are written to the audit log (CMP-AUD-001). The audit log is kept as described in CMP-RET-001. Auditors sample production changes every quarter; a change with fewer than two recorded approvals is reported as a policy violation and the change is rolled back (TECH-DEP-002).

## Responsibilities
- **Authors** request the review early and explain the risk of the change.
- **Reviewers** read the whole change and run it where the risk requires it. Approving without reading is a violation of this standard.
- **Service owners** make sure the code-owner file of the repository is current, and that at least three people can act as second reviewer.
- **Security** checks the approval records of a sample of production changes every quarter and reports the findings to the compliance office.

## Related documents
- The compliance gate for new services: SEC-POL-001.
- Approvals for spending money are a business matter and are described in BIZ-APPR-001; they do not replace the approvals required here.
