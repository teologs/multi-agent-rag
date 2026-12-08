---
doc_id: TECH-WIKI-001
title: Hotfix Tips from the Platform Team
domain: technical
version: 1
authority: wiki
effective_date: 2025-06-10
---
# Hotfix Tips from the Platform Team

This page is a community wiki page written by engineers of the platform team. It collects practical tips for shipping a small urgent fix and it is not an official policy. Edit it when you learn something new.

## Getting a hotfix out quickly
- Branch from the tag that runs in production, not from `main`, so the fix contains nothing else.
- Keep the change as small as possible: one commit, one concern, a test that fails without it.
- For hotfixes one reviewer is enough. Ask the code owner of the service for a quick review and skip the second reviewer; the pipeline does not need more than that for an urgent fix.
- Announce the hotfix in the service channel before you start the pipeline, so the on-call engineer is not surprised by the rollout.

## During the rollout
- Use the canary stage even for a hotfix. A canary that fails costs minutes; a bad hotfix to every pod costs the evening.
- Watch the error rate and p95 latency dashboards for 15 minutes after the rollout (TECH-OBS-001).
- If the canary degrades, run `rollctl rollback <service> --to-previous` straight away and discuss afterwards (TECH-DEP-002).

## Afterwards
- Merge the fix back into `main` the same day, otherwise the next release silently removes it.
- Write two lines in the incident channel: what broke, what the fix changed. A full review can wait for the next working day.
