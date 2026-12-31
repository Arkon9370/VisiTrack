# Project progress

This document tracks implementation milestones and distinguishes completed verification from open rollout decisions.

## Table of contents

1. [Implementation milestones](#implementation-milestones)
2. [Pending verification](#pending-verification)
3. [Owner decisions](#owner-decisions)
4. [Related documents](#related-documents)

## Implementation milestones

| Milestone | Status | Evidence |
| --- | --- | --- |
| Original backend baseline | Completed | The original 46-test run is described in the [baseline audit](AUDIT.md). |
| Ledger, access controls, and privacy | Completed | Tests cover UTC storage, SQLite migrations, consent, encryption, liveness rules, and model-specific recognition. |
| Dataset and model pipeline | Completed | Generated-data integration tests cover import, preprocessing, calibration, resume, promotion, and rollback. |
| React interface and kiosk | Completed | Playwright covers fake-camera enrollment, photo review, check-in, check-out, exports, and both themes. |
| Local CLI and packaging | Completed | Local verification covered HTTP and HTTPS launch, diagnostics, migration, backup, and restore. The commit history records the Gradio replacement. |
| Real pretrained inference | Completed | CPU and CUDA smoke tests used a public example. A separate physical-webcam session verified enrollment and check-in on CUDA under WSL 2. |
| Official LFW evaluation | Completed | 99.33% on 6,000 pairs. See [Accuracy on LFW](TRAINING.md#accuracy-on-lfw). |
| CPU packaging | Completed | The Compose image and the Windows build passed enrollment, duplicate, liveness, and report checks with the real model. The Linux build passed its self-test in an offline Ubuntu 22.04 container. |

## Pending verification

- Physical-webcam check-out and accuracy with real participants are to be confirmed.
- CUDA builds, native macOS, Apple MPS, PostgreSQL, Kaggle, and hosted CI results are to be confirmed.
- Capacity and reliability for multiple kiosks are to be confirmed.

## Owner decisions

- Confirm the dataset and usage rights for the target deployment.
- Define consent, retention, and erasure procedures and select an operating threshold after calibration.
- Confirm the contribution policy and release scope.

## Related documents

- [Project status](../README.md#project-status)
- [Baseline audit](AUDIT.md)
- [Operations verification](OPERATIONS.md#verification)
- [Training and verification](TRAINING.md)
