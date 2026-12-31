# Design decisions

This document records the implementation choices described in the project history and the constraints they impose.

## Table of contents

1. [Decision records](#decision-records)
2. [Related documents](#related-documents)

## Decision records

| Decision | Implementation and consequence |
| --- | --- |
| Editable laptop installation | The CLI builds and serves the browser application from a checkout. The packaged frontend shares the API origin. |
| SQLite and one worker slot | The API holds an exclusive local data-directory lock. SQL tracks jobs, and a local subprocess writes job artifacts. Multiple hosts need shared job coordination. |
| Separate biometric consent choices | Enrollment records consent. Crop retention is off by default, and training use needs a separate opt-in. The first admin is provisioned on loopback or through the local CLI. |
| Explicit dataset provenance | The application accepts lawful user-supplied copies, official LFW pairs, or user-directed Kaggle downloads. VGGFace2 pretraining overlap prevents an independent evaluation using VGGFace2. |
| Compatibility pins | facenet-pytorch constrains the ML stack. The trainer uses PyTorch autocast with BF16 on CUDA devices that support it. The smoke test uses generated data and a small CPU model. |
| Centre-weighted face selection | The face used is the one with the largest area inside the frame, less a penalty for distance from the centre. Picking the largest box alone enrolled bystanders who were half out of the picture. A second face of similar size is refused. |
| Liveness on by default | A head turn must appear step by step across frames. This stops a photo and a swap between two photos. A replayed video still passes, so supervised use is advised where impersonation matters. |
| Employee ID as the tie-breaker | Names can repeat. An optional employee ID tells people apart, and a repeated name without one is refused. |
| Transactional model activation | Promotion requires a held-out baseline comparison or an audited override. Re-embedding relies on retained crops, and the model switch commits with the gallery update. |
| Retire Gradio | The React interface replaced the retired Gradio application. The legacy import command handles JSON/CSV metadata and attendance. People imported without recorded consent need to enroll again. |

## Related documents

- [Architecture](ARCHITECTURE.md)
- [Progress](PROGRESS.md)
- [Training and verification](TRAINING.md)
