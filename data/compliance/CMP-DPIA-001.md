---
doc_id: CMP-DPIA-001
title: Data Protection Impact Assessment Procedure
domain: compliance
version: 1
authority: official
effective_date: 2025-04-15
---
# Data Protection Impact Assessment Procedure

A Data Protection Impact Assessment (DPIA) is a structured assessment of the privacy risk of a processing activity and the measures that reduce it. GDPR requires it before starting processing that is likely to result in a high risk to people. At Acme Platform, a DPIA must be completed before the first production run of a new data processing workflow that meets the triggers below. The business approval chain is in BIZ-DATA-001.

## Step 1: Screening
Every new workflow, and every material change (BIZ-DATA-002), that processes personal data goes through screening. The workflow owner answers the screening questionnaire in the Data Processing Request. The DPO decides within 5 working days (3 for material changes) whether a full DPIA is needed.

## Triggers for a full DPIA
A DPIA is required when at least one is true:
- large scale processing: more than 10,000 individuals, or continuous monitoring;
- special categories of data (health, biometric, political opinion, and so on) or data of children;
- profiling or automated decisions with a significant effect on people;
- combining datasets from different sources in a way that people would not expect;
- new technology or a transfer outside the European Economic Area;
- Restricted data (SEC-POL-007) in the processing.

The screening outcome is recorded even when no DPIA is needed.

## Step 2: Writing the DPIA
The workflow owner drafts the DPIA with the template, and the DPO supports. It contains:
1. Description of the processing: purpose, data categories (the `pii: true` fields), recipients, systems, retention (CMP-RET-001).
2. Necessity and proportionality: why the data is needed and why less data is not enough.
3. Risks to individuals: for example unauthorised access, loss, or wrong decisions, each rated by likelihood and severity.
4. Measures: encryption (SEC-POL-007), access control (SEC-POL-004), masking in logs (SEC-POL-003), deletion jobs, vendor controls (SEC-POL-008).
5. Residual risk and the decision.

## Step 3: Review and decision
The DPO reviews within 10 working days. Possible results: approved, approved with conditions, or rejected. If the residual risk stays high, the DPO consults the supervisory authority before processing starts. The business owner signs the decision as accepting the risk.

## Step 4: Keep it alive
- The DPIA is stored in the processing register.
- It is reviewed every 12 months, at recertification, and on every material change.
- A DPIA is referenced in the compliance gate evidence (SEC-POL-001), and the CAB checks that it is attached (BIZ-CAB-001).

## Who does what
| Role | Duty |
|------|------|
| Workflow owner | Prepares screening and DPIA |
| Business owner | Accepts residual risk |
| DPO | Reviews, advises, records the decision |
| Head of Security | Confirms the technical measures |
