---
doc_id: TECH-DEP-003
title: Legacy VM Deployment Guide (wiki)
domain: technical
version: 1
authority: wiki
effective_date: 2022-06-10
---
# Legacy VM Deployment Guide

Note: this wiki page describes how services were deployed before the move to Kubernetes. It is kept for the few services that still run on virtual machines.

## Deploying a service to a VM
1. Request a virtual machine through the infrastructure ticket queue.
2. Copy the release archive to the VM with `scp` and unpack it into `/opt/services/<name>`.
3. Restart the service with `systemctl restart <name>` and check `journalctl -u <name>`.
4. Ask the operations team to add the VM to the load balancer pool.

## Rollback
Keep the previous archive in `/opt/services/<name>.prev` and swap the directories. There is no automatic rollback and no canary on virtual machines.

New services must not use this process. Use the Kubernetes process instead.
