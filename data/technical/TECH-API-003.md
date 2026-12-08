---
doc_id: TECH-API-003
title: Rate Limiting and Throttling
domain: technical
version: 1
authority: official
effective_date: 2025-04-02
---
# Rate Limiting and Throttling

The API gateway limits how many requests a client may send, to protect the services behind it.

## Default limits
- 100 requests per second per client, with a burst of 200.
- 5,000 requests per minute per client.
- Internal service-to-service calls use a separate, higher quota of 1,000 requests per second.

## What clients see
A client over the limit receives HTTP 429 with error code ERR-4291 and a `Retry-After` header with the number of seconds to wait.

## Requesting a higher limit
Open a request in the platform queue with the expected traffic, the reason and the owning team. Limits are raised per client, never globally. Raising a limit needs approval from the service owner.

## Implementation
The gateway uses a token bucket per client key, stored in a shared cache. If the cache is unreachable the gateway fails open for 60 seconds and raises alert PERF-ALERT-17.
