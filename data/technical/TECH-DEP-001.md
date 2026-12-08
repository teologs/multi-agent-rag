---
doc_id: TECH-DEP-001
title: Microservice Deployment Process
domain: technical
version: 1
authority: official
effective_date: 2025-03-01
---
# Microservice Deployment Process

This is the standard process for deploying a new microservice to the Acme Platform. It applies to every containerised service that runs on the production Kubernetes clusters.

## Prerequisites
1. Register the service in the Service Catalog (entry type `SVC-REG`) with an owning team, an on-call rotation and a data classification label.
2. Create the repository from the `svc-template` scaffold. It contains the Dockerfile, the Helm chart skeleton and the CI configuration.
3. Pass the mandatory compliance gate in the pipeline: container image scan, dependency licence check and the security review sign-off. The gate is described in the compliance policies; a failed gate blocks the release.

## Pipeline stages
1. **Build**: the CI pipeline builds the image and tags it with the commit SHA. Tags such as `latest` are rejected.
2. **Test**: unit tests, contract tests and a smoke test in the `staging` namespace. Minimum unit test coverage is 80 percent.
3. **Scan**: the image scanner (`imgscan`) must report no critical vulnerabilities.
4. **Deploy to staging**: Helm upgrade with `--atomic`; the release is rolled back automatically if readiness probes fail.
5. **Canary in production**: 5 percent of traffic for 15 minutes. See TECH-DEP-002 for the canary and rollback procedure.
6. **Full rollout**: traffic is increased to 25, 50 and 100 percent in steps, with a five minute soak time between steps.

## After the deployment
Check the service dashboard for error rate and p95 latency for 30 minutes. Update the Service Catalog entry with the deployed version. If anything looks wrong, roll back first and investigate afterwards.
