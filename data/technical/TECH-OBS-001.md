---
doc_id: TECH-OBS-001
title: "Observability: Logging, Metrics and Alerts"
domain: technical
version: 1
authority: official
effective_date: 2025-02-01
---
# Observability: Logging, Metrics and Alerts

## Logs
Services write structured JSON logs to standard output. Every log line carries `trace_id`, `service` and `level`. Never log secrets, access tokens or personal data such as names and e-mail addresses.

## Metrics
Each service exposes `/metrics` in the Prometheus format. The mandatory metrics are request rate, error rate, latency histogram and saturation (CPU, memory, pool usage).

## Service level objectives
The default objective for APIs is 99.9 percent availability and p95 latency under 400 ms over 30 days. When the error budget is more than 50 percent used, feature releases pause until it recovers.

## Alerts
- `PERF-ALERT-17`: p95 latency above 800 ms for 10 minutes.
- `PERF-ALERT-22`: error rate above 2 percent for 5 minutes.
- `INFRA-ALERT-03`: pod restart count above 5 in an hour.

Alerts page the on-call engineer only when they are actionable; informational alerts go to the team channel.
