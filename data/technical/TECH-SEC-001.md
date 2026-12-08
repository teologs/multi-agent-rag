---
doc_id: TECH-SEC-001
title: Secrets Management and Key Rotation How-To
domain: technical
version: 1
authority: official
effective_date: 2025-03-12
---
# Secrets Management and Key Rotation How-To

This page explains how to rotate keys technically. The rules about how often and why are in the security policy.

## Where secrets live
Secrets are stored in the central secret manager and injected into pods at start-up. Never put secrets in source code, container images, Helm values or CI variables.

## Rotating an API key
1. Create a new key version with `secretctl create <name>`.
2. Deploy the services with the new version; both versions are valid during an overlap of 24 hours.
3. Verify with `secretctl usage <name>` that the old version is no longer used.
4. Revoke the old version with `secretctl revoke <name> --version <n>`.

## Rotating database passwords
Use the automatic rotation job. The job updates the database user and the secret in one step, and services pick up the new value on their next connection.

## Emergency rotation
If a key may have leaked, revoke it immediately and follow the incident process in TECH-INC-001.
