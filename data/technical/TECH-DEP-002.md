---
doc_id: TECH-DEP-002
title: Canary Releases and Rollback Procedure
domain: technical
version: 1
authority: official
effective_date: 2025-03-01
---
# Canary Releases and Rollback Procedure

## Canary release
A canary sends a small share of production traffic to the new version. The deployment tool `rollctl` promotes the canary automatically when all of these hold for 15 minutes:
- error rate (HTTP 5xx) below 1 percent
- p95 latency not more than 20 percent above the stable version
- no new alert of severity SEV-2 or higher

## Automatic rollback
`rollctl` rolls back on its own when the error rate exceeds 2 percent or when the readiness probe fails on more than 30 percent of canary pods.

## Manual rollback
1. Run `rollctl rollback <service> --to-previous`.
2. Confirm in the dashboard that traffic is back on the previous version.
3. Open an incident record if customers were affected (see TECH-INC-001).
4. Database migrations must be backward compatible for one release, so a rollback never needs a database restore.

## Rollback window
The previous version stays deployed (scaled to zero) for 24 hours after a full rollout, so a rollback takes under two minutes.
