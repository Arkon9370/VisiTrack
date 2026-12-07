# Progress

- [x] Record the clean 46-test Python 3.11 baseline and audit.
- [x] Phase 1. Secure the kiosk/admin split, store UTC, apply SQLite migrations, and test consent, encryption, liveness and the versioned gallery.
- [x] Phase 2. Verify dataset ZIP import, preprocessing and identity splits. Exercise CPU training, interruption/resume, model evaluation, calibration, promotion and rollback.
- [x] Phase 3. Run the fake-camera browser flow, both themes and contrast checks. Save dashboard screenshots.
- [x] Phase 4. Verify the local launcher, doctor, migration, backup and restore. Add CI workflows and replace Gradio with the SPA.
- [x] Run official pretrained inference and quality gating on a public sample image on CPU and CUDA.
- [ ] Deployment validation. Physical webcam, real-data fine-tuning and LFW metrics, Apple MPS, native Windows/macOS and Docker.
- [ ] Owner input for a production rollout. Select data and usage rights, consent/retention policy and operating threshold.
