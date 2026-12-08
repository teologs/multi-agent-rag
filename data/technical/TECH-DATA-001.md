---
doc_id: TECH-DATA-001
title: Implementing a Data Processing Workflow
domain: technical
version: 1
authority: official
effective_date: 2025-04-18
---
# Implementing a Data Processing Workflow

A data processing workflow moves data between systems: ingest, transform and publish. Batch workflows run on the scheduler; streaming workflows run as long-lived services reading from Kafka.

## Design checklist
1. Declare the input and output datasets in the workflow manifest `workflow.yaml`.
2. Tag every field that contains personal data (`pii: true`) so downstream tools can mask or delete it.
3. Make each step idempotent: running it twice must give the same result.
4. Write failed records to a dead letter topic instead of dropping them.

## Batch workflows
Use the scheduler. Jobs have a default timeout of 2 hours and retry three times with exponential backoff.

## Streaming workflows
Consumers use consumer groups. Commit offsets only after the output has been written, to get at-least-once delivery.

## Deployment
Workflows are deployed like any other microservice (TECH-DEP-001). A workflow that processes personal data needs the data processing approvals described in the business and compliance documents before the first production run.
