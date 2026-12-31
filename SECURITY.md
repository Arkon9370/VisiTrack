# Security

This document describes the local security boundary, controls on administrative and kiosk access, and the process for reporting a security issue.

## Table of contents

1. [Deployment boundary](#deployment-boundary)
2. [Access controls](#access-controls)
3. [Recognition limits](#recognition-limits)
4. [Security reports](#security-reports)
5. [Related documents](#related-documents)

## Deployment boundary

VisiTrack targets one trusted local machine. The default launcher listens on loopback and validates expected host names. Protect local storage and backup files with operating-system access controls. Evaluate disk encryption and HTTPS separately from the application's optional biometric payload encryption.

## Access controls

| Control | Behavior |
| --- | --- |
| Admin credentials | Passwords are hashed with bcrypt. The launcher generates and persists a signing key when none is configured. Production rejects historical placeholder secrets. |
| Admin sessions | Signed bearer tokens expire. Administrative endpoints apply role checks. |
| Kiosk sessions | Each short-lived session is scoped to check-in or check-out. Administrative authorization is required for enrollment APIs. |
| Abuse limits | Public kiosk and login requests have in-process limits. Login lockouts expire automatically. Browser frame handling and archive imports enforce size bounds. |
| Logs | Operators can review recognition failures, duplication attempts, and audited administrative actions. |

## Recognition limits

The liveness check is on by default. It asks for a head turn in a random direction and requires the turn to happen gradually across frames, so a printed photo, or swapping between two photos, does not pass. A replayed video or mask can defeat it, and it has not been tested against a labelled spoofing dataset. If impersonation has material consequences, use a supervised attendance procedure and provide an alternative for people who cannot or choose not to use the camera.

Biometric payload encryption covers the classes listed in [Privacy](PRIVACY.md#encryption). Protect names, attendance, audit data, and archives with appropriate local access and storage controls.

## Security reports

1. Contact the repository maintainers privately with the affected version, a description, and reproduction steps.
2. Use synthetic or redacted evidence. Keep participant images, credentials, and database contents out of issue reports.
3. The designated disclosure contact and response policy are to be confirmed.

## Related documents

- [Privacy](PRIVACY.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Operations and backups](docs/OPERATIONS.md#upgrade-and-backups)
