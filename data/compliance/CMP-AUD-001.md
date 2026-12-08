---
doc_id: CMP-AUD-001
title: Audit Logging Standard
domain: compliance
version: 1
authority: official
effective_date: 2025-03-08
---
# Audit Logging Standard

An audit log is a tamper-resistant record of who did what, when and with which result. It is different from the application log that engineers use for debugging (TECH-OBS-001). This standard defines which events must be recorded, what a record contains and how long audit logs are kept.

## Events that must be audited
1. **Deployments and pipeline runs**: who started the run, the commit SHA, the approvers, the compliance gate results (SEC-POL-001) and the deployed version. A deployment audit trail is therefore mandatory, and it is produced by the CI pipeline for every run (TECH-CI-001).
2. **Rollbacks**: every `rollctl rollback` command (TECH-DEP-002).
3. **Access and privilege changes**: grants, revocations, break-glass use and just-in-time sessions (SEC-POL-004).
4. **Secret operations**: creation, reading by a human, revocation (`secretctl`, SEC-POL-002).
5. **Access to Confidential or Restricted data** by humans (SEC-POL-007).
6. **Authentication events**: logins, failed logins and MFA changes.
7. **Approvals** in the approval portal (BIZ-APPR-001), including the CAB decisions (BIZ-CAB-001).
8. **Deletion jobs** and data subject requests (CMP-RET-001, CMP-DATA-001).

## Record content
Each audit record contains: timestamp in UTC, actor (person or service identity), action, target resource, result (success or failure), source address and a `trace_id` or ticket id where available. A record must never contain secrets or the content of personal data; it refers to ids.

## Protection
- Audit logs are written to a separate append-only store. Engineers can read, but nobody can edit or delete records.
- Clocks are synchronised with the platform time source, so that records of different systems can be ordered.
- Access to the audit store is limited to Security, Internal Audit and the DPO, and every query is itself audited.
- Gaps in the audit stream raise an alert to the security team within 15 minutes.

## Retention
Audit logs are kept for **2 years**: the first 90 days searchable online, the rest in the archive. This is the value in the retention schedule CMP-RET-001. Application logs are not audit logs and are kept for 30 days. Logs relevant to an incident are held until Security releases them (SEC-POL-006).

## Use and review
- Security reviews privileged access records weekly.
- Auditors receive samples during the annual audit. A change without a matching audit record is treated as an unapproved change.
- Failed audit log delivery for a service is a finding under SEC-POL-005 with a 30 day deadline.

## Enabling it for a new service
The `svc-template` scaffold turns audit events on by default. Teams must not remove the audit sink from the pipeline configuration; the compliance gate fails when it is missing.
