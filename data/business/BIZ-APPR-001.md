---
doc_id: BIZ-APPR-001
title: Approval Matrix for Spend and Risk
domain: business
version: 1
authority: official
effective_date: 2025-03-01
---
# Approval Matrix for Spend and Risk

This matrix says who must approve a purchase, a project or a change before money is committed or work starts. It applies to every team at Acme Platform. Approvals are recorded in the approval portal; an approval given by e-mail or chat does not count.

## Spend thresholds
The amount is the total contract value over its full term, in EUR, excluding VAT. Splitting one purchase into several smaller ones to stay under a threshold is not allowed.

| Total value | Required approvers |
|-------------|--------------------|
| Up to 2,000 EUR | Team lead |
| 2,001 to 10,000 EUR | Department head |
| 10,001 to 50,000 EUR | Department head and Finance Director |
| 50,001 to 250,000 EUR | Department head, Finance Director and CFO |
| Above 250,000 EUR | CFO and CEO; the CEO informs the board |

A software purchase above 10,000 EUR therefore needs the department head and the Finance Director. In addition, every software purchase that touches customer or personal data needs the security review described in SEC-POL-008 before the purchase order is issued.

## Risk-based approvals
Money is not the only trigger. The following need an extra approver whatever the cost:
- **Change to a Tier 1 service** (see BIZ-SLA-001, for example `payment-gateway` or `orders-api`): Head of Engineering, through the change advisory board (BIZ-CAB-001).
- **New processing of personal data**: the business owner and the Data Protection Officer (DPO). The full chain is in BIZ-DATA-001.
- **Data classified as Restricted** (SEC-POL-007): DPO and Head of Security in addition to the spend approvers.
- **New external vendor with access to production data**: Head of Security, see BIZ-VEND-001 and SEC-POL-008.
- **Exception to a security policy**: Head of Security, valid for at most 90 days and recorded with a compensating control.

## Delegation and absence
An approver may delegate to a named deputy in the portal for up to 30 days. A deputy cannot approve a request that the deputy raised or that concerns their own team's budget. If an approver does not respond within 3 working days, the portal escalates to the next level in the table; after 5 working days the requester may ask the Finance Director to decide.

## Evidence kept
Each approval stores the request id, the approver, the date and the stated reason. Finance keeps these records for 7 years. Auditors sample them every year, so a missing record is treated as a missing approval.

## Related documents
- Budget requests that are not yet in a plan: BIZ-BUD-001.
- Project intake before any approval is asked for: BIZ-INTAKE-001.
- Who owns a service and who to escalate to: BIZ-OWN-001.
