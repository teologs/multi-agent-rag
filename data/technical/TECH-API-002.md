---
doc_id: TECH-API-002
title: API Error Codes Reference
domain: technical
version: 1
authority: official
effective_date: 2025-04-02
---
# API Error Codes Reference

All platform APIs return errors in the same JSON shape: `{"code": "ERR-xxxx", "message": "...", "trace_id": "..."}`.

| Code | HTTP | Meaning | First action |
|------|------|---------|--------------|
| ERR-4010 | 401 | Missing or expired access token | Request a new token |
| ERR-4031 | 403 | Token valid but scope insufficient | Request the missing scope |
| ERR-4291 | 429 | Client rate limit exceeded | Back off and retry with jitter |
| ERR-5001 | 500 | Unhandled internal error | Report the trace_id to the owning team |
| ERR-5021 | 504 | Gateway timeout: a downstream service did not answer within 5 seconds | Check the downstream service health and its latency |
| ERR-5030 | 503 | Service overloaded, load shedding active | Retry later; the owning team should scale the service |

## Retrying
Only idempotent requests (GET, PUT, DELETE) may be retried automatically. Use exponential backoff starting at 200 ms, with a maximum of 3 retries. Never retry ERR-4010 or ERR-4031 without fixing the credentials.

## Trace ids
Every error contains a `trace_id`. Support and on-call engineers use it to find the full request path in the tracing tool.
