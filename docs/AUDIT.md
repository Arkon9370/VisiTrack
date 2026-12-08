# Baseline audit

This document records the state of the original branch and the findings that guided the first implementation pass.

## Table of contents

1. [Baseline verification](#baseline-verification)
2. [Findings](#findings)
3. [Outstanding verification](#outstanding-verification)
4. [Related documents](#related-documents)

## Baseline verification

At commit `60c95c7` the working tree was clean. The host defaulted to Python 3.14 and did not provide a `python` command. After an interrupted installation, the audit used a fresh Python 3.11.18 environment created with uv and the original backend requirements. All 46 original tests and Ruff passed. Starlette emitted a TestClient deprecation warning.

## Findings

| Area | Finding at the baseline | Follow-up scope |
| --- | --- | --- |
| Attendance time | Naive UTC timestamps were compared with naive local dates. | Add UTC persistence and explicit local calendar bounds, with IST and daylight-saving tests. |
| Authorization | Anonymous clients could access people and attendance data and create enrollments. | Protect administrative routes, provision the first admin, remove default signing credentials, and limit kiosk traffic. |
| Recognition | The recognition gallery was rebuilt on each request and could mix model versions. | Keep a model-specific gallery, update it incrementally, and activate replacements transactionally. |
| Storage | The legacy application relied on JSON, CSV, tensors, and face files. | Preserve a migration path and retire Gradio after the replacement workflow. |
| Training | Validation reused training transforms, input images were resized directly, and the candidate was ranked by training loss. | Preprocess once, separate identities across data splits, evaluate against baseline, and support resuming runs. |
| Interfaces | The replacement SPA had yet to be verified. | Exercise the local workflows with a fake camera before validating installation and packaging. |

These are historical findings. Current behavior and status are tracked in [Project progress](PROGRESS.md).

## Outstanding verification

Pretrained CPU and CUDA smoke tests and a physical-webcam enrollment and check-in were completed after the baseline. Physical-webcam check-out, production-dataset accuracy, spoof resistance, native Windows and macOS, Apple MPS, and an end-to-end Docker run are to be confirmed. Dataset availability and usage rights require separate checks.

## Related documents

- [Project status](../README.md#project-status)
- [Project progress](PROGRESS.md)
- [Operations verification](OPERATIONS.md#verification)
