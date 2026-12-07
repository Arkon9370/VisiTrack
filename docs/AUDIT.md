# Baseline audit

The branch was clean at `60c95c7`. The host's default Python is 3.14 and the shell has no `python` command. After the restart interrupted installation, a fresh Python 3.11.18 virtual environment was created with uv and the original backend requirements installed. The original suite passed all 46 tests. Ruff passed. Starlette emitted one TestClient deprecation warning.

## Findings and implementation order

1. The attendance ledger uses naive SQL timestamps populated from UTC, then compares them to naive calendar dates. Apply a UTC persistence adapter and derive day intervals from local midnights. Tests must include IST and both DST transitions.
2. Anonymous requests can read people and attendance and enroll new identities. Protect administrative routes, add a first-admin flow, remove default signing credentials and rate-limit public actions.
3. Recognition rebuilds its gallery and can compare incompatible model versions. Make the gallery version-specific, update it on mutations and preserve individual embeddings. Couple activation to a transactional gallery update.
4. Legacy enrollment writes JSON, tensors, face files and CSV. Preserve a migration path and defer removal of the Gradio app until the web replacement works.
5. Training applies training transforms to validation, ranks checkpoints by train loss and trains on full resized photos. Preprocess once, use identity-disjoint evaluation, compare to the pretrained baseline and publish resumable job artifacts.
6. Build the SPA and verify the local flows with mock recognition before validating packaging and documenting deployment.

Existing SQLite databases and legacy data need upgrades without inventing consent. Real camera quality, spoofing resistance, verification metrics, platform portability and Docker require separate verification. Dataset availability does not establish permission to train or deploy.
