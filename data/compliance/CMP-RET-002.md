---
doc_id: CMP-RET-002
title: Support Records Retention Standard
domain: compliance
version: 1
authority: official
effective_date: 2025-04-12
---
# Support Records Retention Standard

This standard is issued by the customer support compliance team. It sets how long records of customer support are kept and who may read them. It applies to every support channel: tickets, chat transcripts and call notes.

## Why a separate standard
Support records often contain personal data that customers wrote themselves, and they are the evidence when a customer disputes what was agreed. Support therefore keeps them longer than most operational data, and it applies the rules below to all of its tools.

## Retention periods
| Support record | Retention | Starts counting from |
|----------------|-----------|----------------------|
| Support tickets with personal data | 5 years | Ticket closure |
| Chat transcripts | 1 year | End of the conversation |
| Call notes | 1 year | Date of the call |
| Customer satisfaction surveys | 2 years | Date of the answer |

Support tickets that contain personal data are kept for 5 years after the ticket is closed, so that disputes and repeated complaints can be handled with the full history. After that period the ticket is deleted by the automatic deletion job.

## Access
- Only support agents, their team lead and the DPO can read the content of a ticket.
- Access by anyone else needs a ticket of its own with the reason, and it is recorded in the audit log (CMP-AUD-001).
- Exports of support records leave the support tool only as masked samples (SEC-POL-003).

## Deletion
- The deletion job runs every night and removes the records whose period has ended.
- When a customer asks for deletion, the DPO answers within 30 days (CMP-DATA-001). A record that is needed for an open dispute stays until the dispute is closed.
- Deleted records disappear from backups when the backup expires.

## Responsibilities
The support lead owns this standard and reviews the periods once a year together with the DPO. A change of a period is announced to the compliance office before it takes effect.

## Related documents
- The general retention schedule of the company: CMP-RET-001.
- Data subject rights and the DPO: CMP-DATA-001.
