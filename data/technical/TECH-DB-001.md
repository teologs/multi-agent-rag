---
doc_id: TECH-DB-001
title: Database Connection Pooling and Slow Query Runbook
domain: technical
version: 1
authority: official
effective_date: 2025-02-20
---
# Database Connection Pooling and Slow Query Runbook (RB-104)

## Connection pools
Every service uses a connection pool. The recommended pool size is `(2 x CPU cores) + 1` per pod, never more than 20. A pool that is too large overloads the database; a pool that is too small makes requests wait.

Symptom of an exhausted pool: latency rises sharply while database CPU stays low, and logs show `timeout waiting for connection`.

## Finding slow queries
1. Open the database dashboard and sort queries by total time.
2. Run `EXPLAIN (ANALYZE, BUFFERS)` on the worst query.
3. A sequential scan on a large table usually means a missing index.
4. Check for long-running transactions: `SELECT pid, now() - xact_start FROM pg_stat_activity WHERE state <> 'idle'`.

## Fixes
- Add an index with `CREATE INDEX CONCURRENTLY` (never block writes in production).
- Cache read-heavy results with a short expiry.
- Move reporting queries to the read replica.

## Escalation
If the database CPU stays above 80 percent for 10 minutes, page the database on-call engineer (see TECH-INC-001).
