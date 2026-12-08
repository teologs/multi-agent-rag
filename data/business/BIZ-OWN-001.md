---
doc_id: BIZ-OWN-001
title: Service Ownership and Escalation Paths
domain: business
version: 1
authority: official
effective_date: 2025-02-25
---
# Service Ownership and Escalation Paths

Every service, workflow and dataset has an owner who is a named team, not a person who may leave. Ownership is recorded in the Service Catalog (entry type `SVC-REG`, see TECH-DEP-001), together with an on-call rotation and a data classification label.

## Ownership roles
- **Business owner**: a director or above. Accountable for the purpose, the budget and the risk of the service. Signs off data processing (BIZ-DATA-001) and recertifies yearly.
- **Service owner**: the engineering team lead. Responsible for operation, capacity and approving higher rate limits (TECH-API-003).
- **On-call engineer**: first responder for alerts such as `PERF-ALERT-17` or `PERF-ALERT-22` (TECH-OBS-001).
- **Security champion**: a member of each team who coordinates security reviews (SEC-POL-001).
- **Data Protection Officer**: the independent contact for privacy questions.

A service without a named owner and an on-call rotation must not be deployed. If the owning team is dissolved, the Head of Engineering reassigns the service within 10 working days.

## Escalation ladder
Escalate when there is no acknowledgement or no progress within the time shown.

| Level | Who | Escalate when |
|-------|-----|---------------|
| 1 | On-call engineer of the owning team | Page not acknowledged in 10 minutes |
| 2 | Team lead (service owner) | SEV-1 not stabilised in 30 minutes, or SEV-2 in 2 hours |
| 3 | Head of Engineering | SEV-1 above 1 hour, any Tier 1 breach of SLA (BIZ-SLA-001) |
| 4 | CTO | SEV-1 above 4 hours, or any confirmed personal data leak |
| 5 | CEO | Public or regulatory impact, decided by the CTO |

For database issues, page the database on-call engineer when database CPU stays above 80 percent for 10 minutes (TECH-DB-001). Security incidents go to the security team first and follow SEC-POL-006.

## Business escalation
- Approval blocked for more than 3 working days: BIZ-APPR-001 describes the portal escalation.
- Disagreement between two teams about a change: the CAB chair decides (BIZ-CAB-001).
- Vendor dispute: the vendor sponsor and Procurement (BIZ-VEND-001).
- Customer complaints about an outage: the customer support lead, who coordinates communication under BIZ-COMM-001.

## Keeping it current
Owners review their catalog entries every quarter during planning (BIZ-PLAN-001). Entries not updated for 6 months are flagged to the Head of Engineering.

## Facilities
Questions about the office building, access cards and parking are handled by Facilities under BIZ-FAC-001.
