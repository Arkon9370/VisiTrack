# Security

VisiTrack is designed for one trusted local machine. The default launcher listens on loopback, checks expected hostnames and uses a randomly generated signing secret when no explicit value is configured. Production rejects the historical default secrets. Admin passwords are bcrypt-hashed. Bearer sessions have a time limit, administrative routes enforce roles, and public kiosk and login requests have in-process limits. Account lockouts expire automatically.

The kiosk accepts a short-lived session scoped to check-in or check-out. Enrollment APIs require an admin. A face match is used for attendance only. Operator-reviewed logs record failures, duplication attempts and administrative actions. Browser requests and uploaded archives are bounded. Local database and application directories must be protected by OS permissions.

Randomized left/right head movement is a weak liveness check. A replayed video or mask can defeat it. Use additional supervision if impersonation has material consequences. Keep an alternative attendance route for people who cannot or choose not to use the camera.

Use an encrypted and access-controlled disk for the whole installation where the deployment requires it. Biometric payload encryption is separate from TLS and does not cover names, attendance or audit records. Key and backup handling are described in [Privacy](PRIVACY.md) and [Operations](docs/OPERATIONS.md).

For security reports, contact repository maintainers privately with a description and versions. Use synthetic or redacted evidence. Keep participant images, credentials and database contents out of public issues.
