---
doc_id: BIZ-COMM-001
title: Customer Impact Communication
domain: business
version: 1
authority: official
effective_date: 2025-03-05
---
# Customer Impact Communication

This procedure says what we tell customers, who tells them and how fast when a change or an incident affects them. The technical handling is in TECH-INC-001; this document covers the business and communication side.

## Who communicates
The incident commander decides that customers are affected. The **communications lead** (a role in the incident runbook) writes the updates, and the customer support lead approves the wording. Engineers do not write to customers directly. For enterprise customers, the account manager also calls the named contact.

## Incident communication
| Severity | First notice | Update frequency | Final notice |
|----------|--------------|------------------|--------------|
| SEV-1 | Status page within 15 minutes, e-mail to enterprise customers within 30 minutes | Every 30 minutes | Within 1 working day of resolution |
| SEV-2 | Status page within 1 hour if customers are visibly affected | Every 2 hours | Within 2 working days |
| SEV-3 | Not required | None | Release notes only |

Use plain words: what customers see, what is affected (for example "card payments through `payment-gateway`"), what we are doing and when the next update comes. Never include internal hostnames, names of employees, trace ids or guesses about the cause.

## Planned changes
- Maintenance that may cause downtime must be announced 5 working days ahead, which also keeps it outside the SLA downtime calculation (BIZ-SLA-001).
- Breaking API changes need a 6 month deprecation notice, in line with TECH-CI-001, and a message from the product owner to all registered API users.
- The communication plan is part of every CAB submission that affects customers (BIZ-CAB-001).

## Personal data breaches
If personal data is involved, communication follows SEC-POL-006. Legal and the Data Protection Officer decide the content and the timing; the 72 hour deadline to inform the supervisory authority is counted from the moment we become aware. Customers are informed without undue delay when the risk to them is high. Nobody else may announce a breach.

## After the incident
Within 5 working days of resolution, the post-incident review (TECH-INC-001) is summarised for customers who asked. Enterprise customers with a Tier 1 breach receive the service credit calculation with the summary.

## Channels
Status page for all customers, e-mail for registered contacts, account manager calls for enterprise customers. Social media is used only by the communications department, and only to point to the status page.
