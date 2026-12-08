---
doc_id: BIZ-SLA-001
title: Service Level Agreement Tiers
domain: business
version: 1
authority: official
effective_date: 2025-02-20
---
# Service Level Agreement Tiers

Every service in the Service Catalog is assigned one of three tiers. The tier sets the availability promise to customers, the incident response times and the approval rules for changes. The business owner proposes the tier; Engineering and Finance confirm it once a year.

## Availability
| Tier | Availability per calendar month | Typical services | Enterprise contracts |
|------|-------------------------------|------------------|----------------------|
| Tier 1 | 99.95 percent | `payment-gateway`, `orders-api` | Included, this is the enterprise promise |
| Tier 2 | 99.9 percent | Other customer-facing APIs | Optional |
| Tier 3 | 99.5 percent | Internal tools, reporting | Not offered |

The uptime SLA for enterprise customers is therefore **99.95 percent per month**. The default engineering objective of 99.9 percent over 30 days in TECH-OBS-001 is the Tier 2 level; Tier 1 services set a stricter objective of 99.95 percent.

## Incident response times
Severity levels are defined in TECH-INC-001. Times count from the page.

| Severity | Tier 1 response | Tier 1 target resolution | Tier 2 response | Tier 3 response |
|----------|----------------|--------------------------|-----------------|-----------------|
| SEV-1 | 15 minutes | 4 hours | 30 minutes | Next business day |
| SEV-2 | 30 minutes | 8 hours | 1 hour | Next business day |
| SEV-3 | Next business day | 5 working days | Next business day | 5 working days |

For a SEV-1 the status page is updated within 15 minutes, as required by the runbook, and customers are informed under BIZ-COMM-001.

## Service credits
If measured availability in a month is below the tier promise, the customer receives credits on the monthly fee: 10 percent below the promise, 25 percent below 99.0 percent, 50 percent below 95.0 percent. Credits must be claimed by the customer within 30 days of the invoice. Planned maintenance announced 5 working days ahead, and outages caused by the customer, do not count as downtime.

## Measurement
Availability is the share of one-minute probes that succeed, measured at the API gateway, not inside the service. The Service Catalog shows the current month for each service.

## Error budget
When more than 50 percent of the monthly error budget of a service is used, feature releases of that service pause until it recovers (TECH-OBS-001), and the CAB (BIZ-CAB-001) rejects non-urgent changes for it.
