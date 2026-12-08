---
doc_id: SEC-POL-003
title: API Security Standard
domain: compliance
version: 1
authority: official
effective_date: 2025-04-05
---
# API Security Standard

This standard applies to every API on the Acme Platform and to everyone who operates or troubleshoots one. It sets the security rules that apply while building an API and, equally, while investigating a slow or failing API with the guide in TECH-API-001.

## Authentication and authorisation
- External clients use OAuth 2.0 access tokens with a lifetime of at most 15 minutes. A missing or expired token returns ERR-4010; a token without the needed scope returns ERR-4031 (TECH-API-002).
- Scopes follow least privilege: one scope per resource and action.
- Service-to-service calls use mTLS and an `AuthorizationPolicy` (TECH-NET-001). Application code does not manage certificates.
- All external traffic uses TLS 1.2 or higher (SEC-POL-007).

## Rate limiting
- Every API must sit behind the API gateway and its limits: 100 requests per second per client with a burst of 200, and 5,000 per minute (TECH-API-003).
- The limiter must never be disabled in production, not even briefly to test performance.
- A higher limit for a client needs the service owner's approval. Limits above 500 requests per second also need the security team, because they weaken protection against abuse.
- If the gateway cache is unreachable the gateway fails open for 60 seconds; this is accepted only because the alert `PERF-ALERT-17` pages the on-call engineer.

## Personal data in logs
- Logs must not contain access tokens, secrets, passwords, names, e-mail addresses, addresses or payment data. Log identifiers (`trace_id`, user id hash) instead.
- Request and response bodies must not be logged in production. Debug logging of bodies is allowed only in non-production environments.
- If an engineer finds personal data in a log, they report it to the DPO within 1 working day; the log entries are purged under CMP-RET-001.
- Application logs are kept for 30 days.

## Troubleshooting production APIs securely
When following TECH-API-001 in production:
1. Use metrics, distributed traces and the `trace_id` from the error response. These contain no personal data and need no special approval.
2. Do not disable authentication, the rate limiter or mTLS to isolate a problem.
3. Production access follows SEC-POL-004: read-only just-in-time access of at most 4 hours, with the incident or ticket id.
4. Raising log verbosity is allowed up to `INFO`, and `DEBUG` for at most 60 minutes on one service after the service owner agrees, provided bodies and headers stay masked.
5. Do not copy production data to a laptop or a ticket. Use masked samples.
6. ERR-4291 means a client is throttled; handle it with backoff, not by raising the limit as a first reaction.

## Verification
The security review for a new API (SEC-POL-001) checks these points. Findings are tracked under SEC-POL-005.
