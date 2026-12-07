# Architecture

The editable Python package starts one FastAPI process on loopback with SQLite. Alembic tracks the schema and upgrades the original SQL ledger. FastAPI serves the React/Vite production bundle. The browser captures downscaled JPEG frames with `getUserMedia`. A single outstanding WebSocket frame supplies quality, bounding boxes and recognition status. REST upload routes use the same kiosk state machine.

Authentication and attendance identities are separate. Admin tokens authorize reports, settings, enrollment and jobs. A kiosk session is short-lived and scoped to a single clock action. SQLite records UTC and queries use half-open UTC intervals calculated from local day boundaries. Display and reports use the configured IANA zone.

`core/` owns detection, crop alignment, embedding, quality, liveness and vector search. It imports Torch only for ML execution. The process gallery loads only the active model’s embeddings. Enrollment and person updates change the gallery incrementally. It scores individual crops by max or mean of top-k, with a centroid option for comparison.

`training/data.py` manages image manifests, preprocessing and identity splits on disk. The server supervises a subprocess using the SQL job table. The subprocess writes resumable checkpoint files, metrics and a result for the parent. The UI subscribes to job snapshots over authenticated SSE. Promotion stages embeddings before the server commits the target version and its gallery in one transaction. The commit checks that the set of users and retained crops still matches the snapshot.

## Expansion path

- Set `DATABASE_URL` to a managed PostgreSQL instance and test migrations, backup, concurrency and timezone assumptions there. The local maintenance CLI supports SQLite.
- To support multiple API processes, move process-local rate limits, kiosk sessions and job claims to a shared backend. Use leased job claims, heartbeats and stop signals. Invalidate recognition caches across processes after catalog changes.
- Move managed files to shared object storage through a storage interface when multiple workers need them. Keep crop provenance and key management tied to this layer.
- At larger galleries, benchmark exact brute force and optional FAISS on representative hardware before adopting an approximate index or pgvector.
- TLS, admin provisioning, per-device identity, centralized authorization and audit are prerequisites for a shared kiosk fleet. The LAN flag is aimed at trusted local testing.
