---
doc_id: TECH-LOG-001
title: API Access Log Handling
domain: technical
version: 1
authority: official
effective_date: 2025-04-02
---
# API Access Log Handling

Every API of the Acme Platform writes one access log line per request. This page describes what the lines contain, where they are stored and how long they are kept, so that engineers know what they can rely on when they investigate a problem.

## What an access log line contains
Timestamp, HTTP method, path without query string, status code, latency in milliseconds, the calling service identity and the `trace_id`. Query strings, request bodies and authorization headers are never logged, because they may contain personal data or secrets (SEC-POL-003).

## Where the logs are stored
The platform logging agent ships the lines from every pod to the central log store. Dashboards and the incident tooling (TECH-OBS-001, TECH-INC-001) read from this store. Engineers search the logs by `trace_id` or by service name.

## Retention of API access logs
API access logs are kept for 30 days in the central log store and are deleted automatically after that. They are application logs in the sense of the retention schedule (CMP-RET-001). After 30 days only the aggregated metrics remain, so an investigation that starts later than that has to rely on the metrics and on the audit log.

The audit log is a different record: it is kept in its own store for a much longer time, as defined in the audit logging standard (CMP-AUD-001) and the retention schedule (CMP-RET-001). Do not use the audit log as a replacement for API access logs, and do not extend the retention of access logs by copying them elsewhere.

## Practical tips
- When you open an incident, export the access log lines you need into the incident record in the first days, before the retention period ends.
- Search by `trace_id` first; it follows a request through all services.
- A burst of 5xx lines from one caller usually points to a downstream timeout; see TECH-API-002 for the error codes.
