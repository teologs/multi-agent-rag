---
doc_id: CMP-DATA-001
title: Data Protection and Privacy Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-04-10
---
# Data Protection and Privacy Policy

Acme Platform processes personal data of customers, their end users and employees. This policy implements the General Data Protection Regulation (GDPR) in daily practice. The Data Protection Officer (DPO) is the independent contact; reach the DPO through the privacy queue in the portal.

## What is personal data
Any information about an identifiable person: names, e-mail addresses, phone numbers, addresses, IP addresses, customer ids that can be linked to a person, order history and payment details. If in doubt, treat it as personal data. Such data is at least Confidential (SEC-POL-007).

## Principles
1. **Lawful basis**: every processing activity has one documented basis: contract, legal obligation, legitimate interest or consent.
2. **Purpose limitation**: data collected for one purpose is not reused for another without a new assessment.
3. **Data minimisation**: collect only the fields needed. Fields with personal data are marked `pii: true` in `workflow.yaml` (TECH-DATA-001).
4. **Accuracy and storage limitation**: delete data when the retention period in CMP-RET-001 ends.
5. **Integrity and confidentiality**: encryption (SEC-POL-007), access control (SEC-POL-004) and no personal data in logs (SEC-POL-003).

## Storing user e-mail addresses
When a service stores user e-mail addresses, the following apply:
- a documented lawful basis and a stated purpose, in the processing register;
- classification Confidential and encryption at rest;
- access limited to roles that need it, with access logged (CMP-AUD-001);
- deletion 30 days after the account is closed, unless a legal duty requires keeping it (CMP-RET-001);
- e-mail addresses never appear in logs, metrics labels or error messages;
- a DPIA screening before a new workflow starts to process them (CMP-DPIA-001).

## Rights of individuals
Individuals can ask for access, correction, deletion, restriction, portability and objection. Requests are logged in the privacy queue, and the DPO answers within **30 days**. Engineers provide the data or perform the deletion within 10 working days after the DPO's request.

## Privacy by design
New services and workflows record their processing before the first production run. The business side of the approval is BIZ-DATA-001; the technical side is TECH-DATA-001. The security review in SEC-POL-001 checks that the design matches the register.

## Processors and transfers
Vendors that process personal data need a data processing agreement (SEC-POL-008). Transfers outside the European Economic Area need approved safeguards and the DPO's approval.

## Breaches
A suspected breach of personal data is reported at once and handled under SEC-POL-006. The DPO notifies the authority within 72 hours where required.
