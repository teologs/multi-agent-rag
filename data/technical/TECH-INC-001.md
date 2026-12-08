---
doc_id: TECH-INC-001
title: Incident Response Runbook
domain: technical
version: 1
authority: official
effective_date: 2025-02-10
---
# Incident Response Runbook

## Severity levels
- **SEV-1**: full outage or confirmed data loss or leak. Page everyone; update the status page within 15 minutes.
- **SEV-2**: major feature broken for many customers. Page the owning team.
- **SEV-3**: minor degradation with a workaround. Handle in working hours.

## Roles
The incident commander coordinates, the operations lead changes the systems, and the communications lead writes the updates. One person must not hold all three roles in a SEV-1.

## Steps
1. Acknowledge the page and open the incident channel.
2. Stabilise first: roll back the last change or fail over (TECH-DEP-002).
3. Collect the `trace_id` values and the timeline.
4. After resolution, write a post-incident review within 5 working days.

## Security incidents
Suspected leaks of keys or personal data are always at least SEV-2. Contact the security team and do not delete evidence.
