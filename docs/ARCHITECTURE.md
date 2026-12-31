# Architecture

This document describes the application components, their interfaces, the data they handle, and the supported local deployment shape.

## Table of contents

1. [Components](#components)
2. [Data flow](#data-flow)
3. [Storage and database](#storage-and-database)
4. [Design decisions](#design-decisions)
5. [Deployment and limitations](#deployment-and-limitations)
6. [Related documents](#related-documents)

## Components

| Component | Responsibility |
| --- | --- |
| Browser application | Presents the administration interface and kiosk. Captures webcam frames with `getUserMedia` and sends downscaled JPEG images. |
| FastAPI application | Serves the built frontend, authenticates administrative requests, applies kiosk rules, and exposes reports and job status. |
| Recognition layer | Detects and aligns faces, chooses the one in front of the camera, evaluates photo quality, computes embeddings, and compares them with the active model's gallery. |
| Persistence layer | Uses SQLAlchemy with SQLite by default. Alembic tracks schema changes, including upgrades from the original SQL ledger. |
| Worker | Executes training, preprocessing, evaluation, and other long-running jobs in a local subprocess. The application exposes job progress through authenticated server-sent events. |

The [README diagrams](../README.md#architecture) illustrate the component boundaries, data flow, kiosk sequence, and database relationships.

## Data flow

1. **Enrollment.** An administrator records consent, reviews each capture, and submits the images. The server checks that every photo shows the same person and that the face is not already enrolled under another name. The application stores embeddings with the model version. It retains face crops only when separately selected with consent.
2. **Kiosk attendance.** The kiosk creates a short-lived session scoped to a check-in or check-out and carrying a random head-turn request. It sends frames concurrently with the UI displaying feedback, with at most one frame awaiting a server result. REST upload routes use the same attendance rules. Successful transitions enter the attendance ledger.
3. **Reporting.** The database records UTC timestamps. The application calculates local calendar bounds as half-open UTC intervals and formats results using the configured IANA time zone.
4. **Training and activation.** Dataset metadata and artifacts stay on disk. The job table records status. The worker writes checkpoints, metrics, and output files. Promotion stages embeddings and verifies the users and crops still match the snapshot before committing the target version and gallery together.

## Storage and database

The schema associates attendance identities with embeddings, optional face crops, attendance events, and recognition logs. Recognition logs can also represent an unidentified attempt. Admin accounts are separate from biometric identities. Audit records, registered models, application settings, and jobs have their own tables.

| Storage | Contents |
| --- | --- |
| SQLite | People, biometric payloads, consent, attendance, recognition outcomes, admin accounts, audit, model registry, settings, and jobs. |
| Managed files | Dataset imports, aligned crops, provenance manifests, identity splits, checkpoints, and job artifacts. |
| Process memory | Active model's gallery, live frame processing, session state, rate limits, and worker coordination. |

Only embeddings for the active model are used for search. Enrollment and person changes update the local gallery. Similarity can use the maximum, the mean of the highest scores, or a centroid. The encryption scope is described in [Privacy](../PRIVACY.md#encryption).

## Design decisions

The default single-machine layout uses local storage and a loopback listener. The application can start without Torch for administration, while model-dependent features report missing prerequisites. The choice to use a single worker and keep activation transactional is recorded in [Design decisions](DECISIONS.md).

## Deployment and limitations

1. Use the loopback listener for ordinary laptop operation. For trusted LAN testing, configure HTTPS and the expected host names using [Operations](OPERATIONS.md#optional-lan-and-docker).
2. PostgreSQL is configurable through `DATABASE_URL`. Migration, concurrency, timezone, and backup behavior on PostgreSQL are to be confirmed. The maintenance CLI supports SQLite.
3. A future multi-process deployment would need shared rate limits, kiosk sessions, leases, job claims, and gallery invalidation. Multiple workers would also need shared storage and a consistent provenance and key-management policy.
4. Larger galleries need representative benchmarking before adopting approximate search or pgvector. A kiosk fleet would also require per-device identity, centralized authorization, and audit handling.

The application targets one trusted machine. Live attendance on a limited sample and generated-data tests establish that the workflow operates. Deployment accuracy, scale, and spoof resistance require separate evaluation.

## Related documents

- [Project overview](../README.md#overview)
- [Design decisions](DECISIONS.md)
- [Operations](OPERATIONS.md)
- [Privacy](../PRIVACY.md)
