---
doc_id: SEC-POL-002
title: Secrets Management Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-03-12
---
# Secrets Management Policy

A secret is any credential that grants access: API keys, access tokens, database passwords, private keys and signing keys. This policy states the rules. The technical steps for rotation, using `secretctl`, are in TECH-SEC-001.

## Storage
- All secrets live in the central secret manager and are injected into pods at start-up.
- Secrets must never be written to source code, container images, Helm values, CI variables, tickets, chat messages or logs (SEC-POL-003).
- Personal developer machines must not hold production secrets. Local development uses separate, non-production secrets.

## Rotation schedule
| Secret type | Maximum age |
|-------------|-------------|
| API keys and service tokens | 90 days |
| Database passwords | 30 days, rotated by the automatic rotation job |
| Signing and encryption keys | 12 months |
| mTLS certificates | 24 hours, handled by the service mesh (TECH-NET-001) |
| Human passwords | No forced expiry; MFA is mandatory (SEC-POL-004) |

For API keys, the old and new key versions overlap for 24 hours so that services can switch without downtime.

## Detection
A secret scanner runs on every pull request and on a nightly scan of all repositories. A detected secret is treated as leaked, even if it was removed in a later commit, because the repository history still contains it.

## Suspected compromise
1. Revoke the secret immediately with `secretctl revoke`; do not wait for the overlap period.
2. Create and deploy the replacement within 4 hours.
3. Open an incident. A suspected leak of keys is at least SEV-2 (TECH-INC-001 and SEC-POL-006).
4. Check the access logs of the secret manager for use of the old value (CMP-AUD-001).

## Ownership and access
Each secret has an owning team recorded in the secret manager. Access to a secret is limited to the services that need it; humans read production secrets only under break-glass access with a ticket (SEC-POL-004). The secret manager logs every read and writes it to the audit log.

## Compliance checking
The compliance gate rejects a release when the secret scanner reports findings (SEC-POL-001). A quarterly report lists secrets older than their maximum age. An owner with an overdue secret has 14 days to rotate it before the Head of Security escalates to the Head of Engineering.
