---
doc_id: TECH-NET-001
title: Service Mesh and mTLS Configuration
domain: technical
version: 1
authority: official
effective_date: 2025-01-30
---
# Service Mesh and mTLS Configuration

All service-to-service traffic inside the clusters is encrypted with mutual TLS (mTLS), handled by the service mesh sidecar. Application code does not manage certificates.

## Enabling the mesh for a service
Add the label `mesh: enabled` to the namespace. New pods then get a sidecar proxy automatically.

## Certificates
Certificates are issued by the internal certificate authority and rotated automatically every 24 hours.

## Authorization policies
By default a service accepts calls only from services listed in its `AuthorizationPolicy`. A call from an unlisted service fails with HTTP 403.

## Troubleshooting
- `connection reset by peer` between two services usually means one side is not in the mesh.
- Use `meshctl check <service>` to see the policy and certificate state.
