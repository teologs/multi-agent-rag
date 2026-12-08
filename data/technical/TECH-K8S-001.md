---
doc_id: TECH-K8S-001
title: Kubernetes Resource Limits and Autoscaling
domain: technical
version: 1
authority: official
effective_date: 2025-01-15
---
# Kubernetes Resource Limits and Autoscaling

## Requests and limits
Every container must set CPU and memory requests and a memory limit. Defaults for a new service are 250m CPU and 256Mi memory as requests, and a 512Mi memory limit. Do not set a CPU limit below 500m for latency-sensitive APIs: CPU throttling shows up as unexplained latency spikes.

## Horizontal autoscaling
Services use a Horizontal Pod Autoscaler (HPA) on CPU utilisation with a target of 65 percent. Minimum replicas is 2 in production so a single pod failure never causes an outage. Maximum replicas must be agreed with the platform team to protect cluster capacity.

## Readiness and liveness probes
- The readiness probe decides whether a pod receives traffic. It must check dependencies the service cannot work without.
- The liveness probe only restarts a stuck process. It must not check dependencies, otherwise one slow database restarts every pod.

## Common problems
- **OOMKilled**: the memory limit is too low or there is a leak. Check the memory graph before raising the limit.
- **CrashLoopBackOff**: read `kubectl logs --previous` for the reason.
