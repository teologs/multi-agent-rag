---
doc_id: CMP-RET-001
title: Data Retention Schedule
domain: compliance
version: 1
authority: official
effective_date: 2025-04-12
---
# Data Retention Schedule

This schedule says how long each category of data may be kept and when it must be deleted. Keeping data longer than needed is a compliance risk (CMP-DATA-001, storage limitation) and increases the damage of a breach. The retention period of every dataset must be written in the Data Processing Request (BIZ-DATA-001) and in the Service Catalog.

## Schedule
| Data category | Retention | Starts counting from |
|---------------|-----------|----------------------|
| Customer records (account, contract, billing) | 6 years | End of the contract |
| Order and invoice data (`orders-api`) | 10 years | End of the financial year, tax law |
| Payment transaction records (`payment-gateway`) | 7 years | Date of the transaction |
| User account data, including e-mail addresses | 30 days | Account closure |
| Support tickets with personal data | 3 years | Ticket closure |
| Application logs | 30 days | Log creation |
| Audit logs | 2 years | Log creation (see CMP-AUD-001) |
| Backups | 35 days | Backup creation |
| Marketing consents and objections | Duration of the consent plus 3 years | Withdrawal |
| Recruitment data of unsuccessful candidates | 6 months | End of the process |
| Vendor files | 7 years | End of the contract (SEC-POL-008) |
| Breach register | 5 years | Date of entry (SEC-POL-006) |

So customer records are kept for 6 years after the end of the contract, and the e-mail address of a closed account is removed after 30 days unless a longer legal duty applies to the same data, for example invoices.

## Deletion rules
- Deletion is automatic where possible: workflows include a deletion step, and datasets have a time-to-live.
- Deleted data disappears from backups at the latest when the backup expires (35 days).
- Data about a person that must be kept for a legal duty is restricted to the team that needs it and removed from other systems.
- When an individual requests deletion, the DPO answers within 30 days (CMP-DATA-001), unless a legal retention duty overrides it. The reason is recorded.

## Legal hold
Legal can place a hold on data needed for a dispute or investigation. A hold suspends deletion for the named data only, and Legal reviews it every 6 months. During a security incident, logs are kept until Security releases them (SEC-POL-006).

## Evidence
Deletion jobs write an audit record (CMP-AUD-001). Owners confirm at annual recertification (BIZ-DATA-002) that deletion works. The DPO samples datasets every quarter and reports overdue data.

## Changes to the schedule
A longer retention than shown here is a material change and needs DPO approval and, usually, an updated DPIA (CMP-DPIA-001).
