---
doc_id: SEC-POL-005
title: Vulnerability Management Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-03-18
---
# Vulnerability Management Policy

Vulnerabilities in our code, dependencies and infrastructure must be found early and fixed within defined times. This policy defines the scanning requirements and the remediation deadlines.

## Scanning requirements
| Scan | Tool or step | Frequency |
|------|--------------|-----------|
| Dependency vulnerability scan | CI pipeline (TECH-CI-001) | Every pull request |
| Container image scan | `imgscan` | Every build, and weekly for images already running |
| Static analysis | CI pipeline | Every pull request |
| Infrastructure and cluster configuration scan | Platform team scanner | Weekly |
| External penetration test | Independent third party | Once a year for Tier 1 services, and after major changes |

A critical finding in the dependency scan fails the build, and a critical finding in `imgscan` blocks the release (SEC-POL-001).

## Severity and remediation deadlines
Severity follows the CVSS base score, adjusted by the service owner and approved by Security if the adjustment lowers it.

| Severity | CVSS | Fix deadline |
|----------|------|--------------|
| Critical | 9.0 to 10.0 | 7 days |
| High | 7.0 to 8.9 | 30 days |
| Medium | 4.0 to 6.9 | 90 days |
| Low | Below 4.0 | Next planned maintenance, at most 180 days |

If a vulnerability is actively exploited, the fix deadline is 48 hours for any severity, and the issue is handled as an incident (SEC-POL-006).

## Process
1. The scanner creates a ticket assigned to the owning team in the Service Catalog.
2. The owner fixes, mitigates or requests an exception.
3. After the fix, the owner re-scans and closes the ticket with the scan result.

## Exceptions
An exception to a deadline needs the Head of Security, a compensating control (for example a network restriction) and an expiry date at most 90 days away. Exceptions for Tier 1 services (BIZ-SLA-001) are reported to the change advisory board.

## Reporting
Security publishes a monthly report: open findings per service and age. Findings over deadline are escalated through the ladder in BIZ-OWN-001, and overdue critical findings appear in the quarterly planning inputs (BIZ-PLAN-001).
