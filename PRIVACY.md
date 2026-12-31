# Privacy and biometric data

This document describes the data VisiTrack handles, how to manage consent and deletion, and the scope of encryption and retention.

## Table of contents

1. [Data handling](#data-handling)
2. [Consent and erasure](#consent-and-erasure)
3. [Retention](#retention)
4. [Encryption](#encryption)
5. [Operational responsibilities](#operational-responsibilities)
6. [Related documents](#related-documents)

## Data handling

| Data | Storage and use |
| --- | --- |
| Enrollment and attendance | The database holds names, optional employee IDs, enrollment state, consent timestamps, embeddings, attendance, recognition outcomes, and administrative audit records. |
| Enrollment crops | Stored only when separately enabled with consent. Training use requires its own opt-in. |
| Kiosk frames | Processed in memory for the current recognition request. |
| Datasets and runs | Import and capture store selected images, derived crops, provenance, splits, and run metadata. Trained model files can carry privacy risk. |

## Consent and erasure

1. Verify the identity of the requester before carrying out an authorized erasure request.
2. In **People**, select **View**, then **Delete data**. The action removes the person, their attendance, embeddings, retained crops, and copies linked through the enrolled-faces importer.
3. Check source folders and archives, independently imported copies, exported reports, backups, and trained models separately. Retraining from a corrected dataset may be necessary because deleting a record leaves earlier model training intact.

Wait for dependent jobs to complete or stop them before erasure.

## Retention

A nonzero setting expires old enrollment crops and recognition logs. Managed enrolled-face copies linked to expired crops are also removed. Attendance, embeddings, independently captured or imported datasets, and audit entries have separate operator-controlled lifecycles.

## Encryption

Before enrollment or import, set `VISITRACK_ENCRYPTION_KEY` or `VISITRACK_ENCRYPTION_KEY_FILE` to enable Fernet encryption for new biometric blobs and managed images. Existing plaintext remains readable until rewritten. Names, metadata, reports, logs, backups of plaintext, and model files remain outside blob encryption.

To create a keyfile without overwriting an existing key, run this from the virtual environment. Restrict access to the account running VisiTrack, and store the key separately from the data and its backups.

```bash
python -c "from cryptography.fernet import Fernet; f = open('visitrack.key', 'xb'); f.write(Fernet.generate_key()); f.close()"
```

## Operational responsibilities

The app sends no telemetry. Browser camera access requires permission. Network requests can occur during installation and explicit model or dataset downloads.

Obtain appropriate permission for attendance and dataset use. Local privacy and employment rules may apply, including India's DPDP Act or the GDPR. This is general information. [India Code](https://www.indiacode.nic.in/indiacode/handle/123456789/22037?view_type=browse), [Gazette of India text](https://egazette.gov.in/WriteReadData/2023/248045.pdf), [EU GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj), [EU GDPR English text](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng/)

## Related documents

- [Security](SECURITY.md)
- [Dataset provenance](docs/DATASETS.md)
- [Operations and backups](docs/OPERATIONS.md#upgrade-and-backups)
