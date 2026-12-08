---
doc_id: SEC-POL-004
title: Access Control Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-02-28
---
# Access Control Policy

This policy governs who can access which systems and data at Acme Platform. The goal is least privilege: a person or service gets only the access needed for the current task, for as long as needed.

## Principles
- Access is granted by role (role-based access control). Roles are defined per team and reviewed every quarter.
- Multi-factor authentication (MFA) is mandatory for all human access to corporate and production systems.
- Shared accounts are prohibited. Every action must be attributable to one person or one service identity (CMP-AUD-001).
- Production deployment credentials belong to the pipeline. Engineers deploy through the pipeline only (SEC-POL-001).

## Production access
| Access type | Rules |
|-------------|-------|
| Read-only (dashboards, logs, traces) | Granted to on-call engineers of the owning team by default role |
| Elevated (shell, `kubectl exec`, database read) | Just-in-time request with a ticket or incident id; approved by the service owner; at most 4 hours; automatically revoked |
| Database write access | Only through approved migrations; manual write needs the service owner and the Head of Security |
| Break-glass | During a SEV-1 only, approved by the incident commander; reviewed by Security within 1 working day |

Access to Restricted data (SEC-POL-007) needs, in addition, the written approval of the data owner and is limited to named people.

## Joiners, movers and leavers
- New access is requested in the portal and approved by the line manager and the resource owner.
- When a person changes team, old access is removed within 5 working days.
- When a person leaves, all access is revoked within 24 hours; vendor staff are handled the same way (SEC-POL-008).

## Access reviews
Resource owners review who has access every quarter. Privileged roles are reviewed monthly. Unconfirmed access is removed after 14 days. The results are retained as audit evidence for 2 years (CMP-AUD-001).

## Service identities
Services authenticate with mTLS identities from the service mesh (TECH-NET-001), and each service is allowed to call only the services in its `AuthorizationPolicy`. Service secrets follow SEC-POL-002.

## Violations
Unauthorised access is a security incident (SEC-POL-006). Repeated or deliberate violations are handled by HR. Access exceptions need the Head of Security, are limited to 90 days and are recorded.
