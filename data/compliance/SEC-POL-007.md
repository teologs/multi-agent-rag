---
doc_id: SEC-POL-007
title: Data Classification and Encryption Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-03-25
---
# Data Classification and Encryption Policy

Every dataset, database and service at Acme Platform carries a data classification label. The label decides how the data must be protected, who may see it and how long it can be kept. The Service Catalog entry of a service must state the label (TECH-DEP-001).

## Classification levels
| Level | Definition | Examples |
|-------|------------|----------|
| Public | Approved for release | Marketing pages, public API documentation |
| Internal | For employees only; low harm if leaked | Runbooks, internal plans |
| Confidential | Harmful if leaked; includes all personal data | Customer records, e-mail addresses, order history |
| Restricted | Severe harm or legal duty if leaked | Payment card data processed by `payment-gateway`, authentication secrets, special categories of personal data |

The owner of the data assigns the label, and the highest label among the fields of a dataset applies to the whole dataset. Fields containing personal data are marked `pii: true` in `workflow.yaml` (TECH-DATA-001).

## Encryption at rest
- Confidential and Restricted data must be encrypted at rest with AES-256 or stronger. This applies to databases, object storage, queues, backups and the volumes of the Kubernetes clusters.
- Encryption at rest is enabled by default on platform storage. A team that creates storage outside the platform defaults must ask the security team to verify it before the compliance gate (SEC-POL-001).
- Keys are managed by the central key service. Encryption keys are rotated every 12 months (SEC-POL-002).
- Restricted data additionally needs field-level encryption of the sensitive fields.

## Encryption in transit
- External traffic: TLS 1.2 or higher; weaker protocols are disabled at the gateway (SEC-POL-003).
- Internal traffic: mutual TLS through the service mesh, which is mandatory for all namespaces labelled `mesh: enabled` (TECH-NET-001).
- Data sent to a vendor travels only through the encrypted channels approved in the vendor review (SEC-POL-008).

## Handling rules
| Level | Access | Logs | Test environments |
|-------|--------|------|-------------------|
| Public | Anyone | Allowed | Allowed |
| Internal | Employees | Allowed | Allowed |
| Confidential | Need to know, role-based (SEC-POL-004) | Identifiers only | Masked data only |
| Restricted | Named people, data owner approval | Never | Never |

## Reclassification
A change to a higher level counts as a material change of a data processing workflow (BIZ-DATA-002) and needs the DPO's review. Downgrading needs the data owner and the Head of Security.
