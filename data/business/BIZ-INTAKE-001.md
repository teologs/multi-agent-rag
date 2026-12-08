---
doc_id: BIZ-INTAKE-001
title: Project Intake Process
domain: business
version: 1
authority: official
effective_date: 2025-03-10
---
# Project Intake Process

Every new project, larger than five person-days of work or touching a customer-facing service, starts with an intake request. Intake gives the Portfolio Board one place to see demand, so that capacity is planned in the quarterly cycle (BIZ-PLAN-001) and nobody starts work that nobody approved.

## Who can submit
Any employee can submit an idea, but the request must name a **business owner** at director level or above and a **delivery team**. A request without a business owner is returned unread.

## The intake form
The form in the project portal asks for:
1. A problem statement in plain words and the expected benefit in EUR or in hours saved.
2. The affected services, using the exact names from the Service Catalog (for example `payment-gateway` or `orders-api`).
3. Whether personal data is processed. If yes, the request is flagged "data processing" and follows BIZ-DATA-001 in parallel.
4. Whether a new vendor is involved (see BIZ-VEND-001).
5. A rough size: S (up to 20 person-days), M (21 to 100) or L (above 100).
6. The requested start date and any hard deadline, such as a contract or a legal date.

## Triage
The Portfolio Board meets every Tuesday at 14:00 CET and triages all requests received by Monday noon. Possible outcomes:
- **Accepted**: placed in the current or next quarter's plan, with a named project manager.
- **Needs information**: the requester has 10 working days to answer, then the request closes.
- **Deferred**: valid, but there is no capacity; it is reconsidered at the next quarterly planning.
- **Rejected**: with a written reason.

Size S projects with a cost below 2,000 EUR can be accepted by the team lead alone, in line with BIZ-APPR-001.

## After acceptance
The project manager creates the project record, requests the budget if it is not yet planned (BIZ-BUD-001) and books the change advisory board slot for the first production change (BIZ-CAB-001). Technical work follows the standards in TECH-CI-001 and TECH-DEP-001.

## Service level of intake
A complete request receives a triage decision within 5 working days. The Portfolio Board publishes the decision list every Wednesday morning in the portfolio channel.

## Common reasons for return
- No business owner or no benefit statement.
- Service names that are not in the Service Catalog.
- A data-processing request that says "no personal data" while the dataset contains customer e-mail addresses. The DPO checks this at screening (CMP-DPIA-001).
