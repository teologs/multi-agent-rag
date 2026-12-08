---
doc_id: TECH-API-001
title: API Performance Troubleshooting Guide
domain: technical
version: 1
authority: official
effective_date: 2025-05-15
---
# API Performance Troubleshooting Guide

Use this guide when an API is slow or timing out. Work through the steps in order; each one rules out a common cause.

## Step 1: Measure
Open the service dashboard and note the p50, p95 and p99 latency and the error rate. A high p99 with a normal p50 points to a few slow requests (slow queries, lock contention). A high p50 means the whole service is slow (CPU, saturated pool).

## Step 2: Find the slow part
Open a distributed trace of a slow request in the tracing tool. The longest span shows where time is spent: the database, a downstream service or the service itself.

## Step 3: Check the usual suspects
- **Database**: look for slow queries and exhausted connection pools. See TECH-DB-001 and runbook RB-104.
- **Resource limits**: CPU throttling in the pod metrics means the CPU limit is too low (TECH-K8S-001).
- **Downstream timeouts**: error ERR-5021 (gateway timeout) in the logs means a dependency did not answer in time.
- **Cache**: a falling cache hit rate sends every request to the database.
- **Rate limiting**: ERR-4291 means clients are throttled, not that the service is slow (TECH-API-003).

## Step 4: Fix and verify
Apply one change at a time and compare p95 latency before and after. Record the finding in the service's runbook.

## Security note
Never disable authentication or the rate limiter to "test performance" in production. Debug logging that prints request bodies must not be switched on in production because it can expose personal data.
