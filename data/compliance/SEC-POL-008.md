---
doc_id: SEC-POL-008
title: Third-Party Risk Management Policy
domain: compliance
version: 1
authority: official
effective_date: 2025-04-01
---
# Third-Party Risk Management Policy

Suppliers can introduce security and privacy risk into Acme Platform. This policy sets the risk assessment that must be done for every vendor, library provider and service provider. The business onboarding steps, approvals and timelines are in BIZ-VEND-001; this policy defines the risk rules that process applies.

## Risk tiers
| Tier | Criteria | Requirements |
|------|----------|--------------|
| Critical | Processes Restricted data or has access to production systems, or an outage stops a Tier 1 service | SOC 2 Type II or ISO 27001, security questionnaire, annual review, penetration test summary, exit plan |
| High | Processes Confidential data, including all personal data | Security questionnaire, certificate or equivalent evidence, DPA, annual review |
| Standard | No access to Acme Platform data or systems | Basic questionnaire, review every 2 years |

Security assigns the tier within 5 working days of the sponsor's request (SEC-POL-007 gives the data levels).

## Mandatory contract terms
- Data processing agreement (DPA) for any vendor that processes personal data, with the duties of CMP-DATA-001: processing only on our instructions, sub-processor approval, deletion on exit.
- Breach notification to us within 24 hours of the vendor's discovery, so that we can meet the 72 hour deadline in SEC-POL-006.
- Right to audit, or delivery of an independent audit report each year.
- Data location in the European Economic Area, or approved transfer safeguards.

## Access for vendors
Vendor staff get named accounts, MFA and just-in-time access only (SEC-POL-004). Shared vendor accounts are prohibited. Access is removed within 24 hours after the contract or the task ends.

## Software dependencies
Open source and commercial libraries are third parties as well. The dependency scan and the licence check in the compliance gate (SEC-POL-001) are our control. A library with no maintenance for 12 months must be justified by the owning team.

## Monitoring
Security checks vendor security news and certificate expiry quarterly. A Critical vendor with a major incident triggers an immediate review and, if needed, suspension of access. Contract exit follows BIZ-VEND-001: deletion confirmation within 30 days.

## Records
The risk assessment and evidence are stored in the vendor file for 7 years after the end of the contract.
