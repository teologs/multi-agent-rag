---
doc_id: TECH-CI-001
title: Continuous Integration Standards
domain: technical
version: 1
authority: official
effective_date: 2025-01-10
---
# Continuous Integration Standards

Every repository runs the standard pipeline on each pull request.

## Required checks
- Build and unit tests with at least 80 percent line coverage.
- Static analysis and formatting check.
- Dependency vulnerability scan; critical findings fail the build.
- Container image scan (`imgscan`) for services.

## Branching
Work happens on short-lived branches. The `main` branch is always deployable. Merges need one approving review from a code owner.

## Build speed
The pipeline caches dependencies. A build that takes longer than 10 minutes should be split or its tests parallelised.

## Versioning
Services use semantic versioning for their public APIs. Breaking changes need a new API major version and a 6 month deprecation notice.
