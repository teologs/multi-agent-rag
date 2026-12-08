---
doc_id: BIZ-CAB-001
title: Change Advisory Board Rules and Schedule
domain: business
version: 1
authority: official
effective_date: 2025-02-15
---
# Change Advisory Board Rules and Schedule

The Change Advisory Board (CAB) reviews production changes that carry business risk. It does not replace the technical checks in the pipeline (TECH-DEP-001) or the compliance gate (SEC-POL-001); it makes sure that the right people know about a change and accept its risk and timing.

## Members and quorum
The CAB chair is the Head of Engineering. Standing members are the Head of Security, a Finance representative, the customer support lead and one delegate from each product department. A meeting needs a quorum of 3 members including the chair or the chair's deputy.

## Schedule
- Regular meetings: Tuesday and Thursday at 10:00 CET, 30 minutes.
- Submission deadline: 2 working days before the meeting, by 12:00 CET.
- **Change freeze**: from 15 December to 5 January, and during the last 3 working days of each quarter for Tier 1 services. Only emergency changes are allowed in a freeze.

## Change types
| Type | Approval | Example |
|------|----------|---------|
| Standard | Pre-approved, no meeting; logged | Rolling out a patch release of a Tier 3 service through the normal pipeline |
| Normal | CAB decision | First production deployment of a new microservice, schema change, change of a rate limit |
| Emergency | Incident commander plus one CAB member | Fix during a SEV-1 or SEV-2 (TECH-INC-001) |

A change is **Normal** automatically when it affects a Tier 1 service (BIZ-SLA-001), starts processing personal data (BIZ-DATA-001) or changes customer-visible behaviour.

## What a submission must contain
1. Change description, services and expected customer impact.
2. The rollback plan with `rollctl` and the rollback window (TECH-DEP-002).
3. Evidence that the compliance checks passed (SEC-POL-001).
4. The planned time. Production deployments run between 08:00 and 16:00 CET on working days, never on Fridays for Tier 1 services.
5. The communication plan if customers are affected (BIZ-COMM-001).

## Decisions
The CAB records one of: approved, approved with conditions, rejected, postponed. Decisions are final for 30 days; after that the change must be re-submitted. An emergency change must be reviewed by the CAB at the next meeting; if the review finds that the change was not an emergency, the owning team gets a written finding.

## Audit trail
Minutes and decisions are stored for 2 years, consistent with CMP-AUD-001.
