# Decisions

- **Editable laptop installation.** The CLI builds and serves the SPA from a checkout. There is no separate runtime frontend server and no workspace cloud dependency.
- **SQLite and a single worker slot.** The API holds an exclusive local data-directory lock. SQL stores job state and the worker subprocess produces disk artifacts. A shared queue and enterprise identity provider belong to a future multi-device deployment.
- **Conservative biometric defaults.** Enrollment records consent, crop retention is off by default and training use needs separate opt-in. The first admin is provisioned on loopback or through the local CLI.
- **Data rights and evaluation.** Public dataset import uses user-supplied copies and official LFW pairs, with an optional user-directed Kaggle CLI import. No unverified mirror is bundled or configured. VGGFace2 pretraining overlap precludes independent evaluation on VGGFace2.
- **Compatibility pins.** FaceNet’s dependency metadata constrains the ML stack. Mixed precision uses Torch’s unified autocast with BF16 when the CUDA device supports it. The smoke path uses a small deterministic CPU model.
- **Model changes.** Publication requires held-out baseline comparison or an audited override. Activation and gallery write are transactional. Retained crops are required to re-embed.
- **Retired Gradio.** JSON/CSV legacy metadata and attendance have an explicit import command. Legacy images and tensors need renewed consent and enrollment before use.
