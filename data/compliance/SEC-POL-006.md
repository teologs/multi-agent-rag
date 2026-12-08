---
doc_id: SEC-POL-006
title: Security Incident Response and Breach Notification Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-02-12
---
# Security Incident Response and Breach Notification Policy

This policy applies to security events: suspected or confirmed unauthorised access, leaked secrets, malware, and loss or exposure of personal data. The general incident runbook, with roles and severity levels, is TECH-INC-001. This policy adds the security and legal obligations on top of it.

## Classification
- A security event is at least **SEV-2**, as in the runbook. Confirmed exposure of personal data or customer data is **SEV-1**.
- Anyone who suspects a security event reports it at once to the security team and the on-call engineer. Reporting in good faith is never punished.

## First hour
1. Open an incident and name an incident commander. Name a **security lead** from the security team.
2. Contain: revoke credentials with `secretctl revoke` (SEC-POL-002), remove access (SEC-POL-004), isolate the affected pods.
3. Preserve evidence. Do not delete logs, restart affected hosts without a snapshot or reset systems before Security allows it.
4. Start the incident timeline with `trace_id` values and the times of actions.

## Personal data breaches
Timeline from the moment we become aware:
| Deadline | Action |
|----------|--------|
| 4 hours | The Data Protection Officer (DPO) is informed |
| 72 hours | The DPO notifies the supervisory authority, unless the breach is unlikely to risk people's rights |
| Without undue delay | Affected individuals and enterprise customers are informed when the risk to them is high (BIZ-COMM-001) |

Only the DPO and Legal decide whether notification is required. The incident record states the data categories, the approximate number of people, the likely consequences and the measures taken. These notes are a breach register and are kept for 5 years.

## Closing
- The post-incident review is written within 5 working days (TECH-INC-001). For a security incident the review also lists the control that failed and a corrective action with an owner and a date.
- Security checks that audit logs (CMP-AUD-001) were complete and not altered.
- Corrective actions that need money use the unplanned route in BIZ-BUD-001.

## Exercises
Security runs one tabletop exercise per half year, and a restore and failover test for Tier 1 services once a year. Results go to the Head of Engineering.
