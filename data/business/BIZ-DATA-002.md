---
doc_id: BIZ-DATA-002
title: Business Owner Sign-off for Changes to Existing Data Processing Workflows
domain: business
version: 1
authority: official
effective_date: 2025-04-22
---
# Business Owner Sign-off for Changes to Existing Data Processing Workflows

This document covers changes to a data processing workflow that is already approved and running. For a brand new workflow, the full chain in BIZ-DATA-001 applies instead. The two documents look alike on purpose: the steps are the same family, but the approvers and the timelines are lighter for changes.

## Classifying the change
The workflow owner decides the class in the change request, and the DPO may overrule it.

**Minor change.** The purpose, the data categories, the recipients and the storage location stay the same. Examples: performance tuning, a bug fix, a new retry policy, a schema change that only renames a field.
- Approval: workflow owner and business owner (2 working days).
- Process: a Standard change under BIZ-CAB-001 when it follows the pipeline in TECH-DEP-001; no DPIA.
- The processing register entry is updated within 5 working days.

**Material change.** Any one of the following makes the change material:
- a new category of personal data, or a field newly marked `pii: true` in `workflow.yaml`;
- a new purpose for data that is already held;
- a new recipient, for example a new vendor (BIZ-VEND-001) or a transfer outside the European Economic Area;
- longer retention than stated in CMP-RET-001 or in the original request;
- a change of the data classification to a higher level (SEC-POL-007).

A material change is treated nearly like a new workflow: a new Data Processing Request, business owner sign-off, DPO screening and, if the screening says so, an updated DPIA (CMP-DPIA-001), then a Normal change at the CAB. The DPO answers a screening of a material change in 3 working days, shorter than for a new workflow.

## Annual recertification
Each year in January the business owner recertifies every workflow they own: is it still needed, is the data still minimal, is the retention still right? A workflow without recertification by 31 January is flagged to the Head of Engineering and may be suspended after a further 30 days.

## Retirement
When a workflow is retired, the owner schedules deletion of its datasets according to CMP-RET-001 and removes its Service Catalog entry. The business owner signs the retirement.

## Quick comparison
| Aspect | New workflow (BIZ-DATA-001) | Minor change | Material change |
|--------|----------------------------|--------------|-----------------|
| Business owner sign-off | yes | yes | yes |
| DPO screening | yes, 5 days | no | yes, 3 days |
| DPIA | if high risk | no | if screening says so |
| CAB type | Normal | Standard | Normal |
