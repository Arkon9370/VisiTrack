# Privacy and biometric data

VisiTrack stores names, user state, enrollment consent timestamps, biometric embeddings, attendance, recognition outcomes and administrator audit records in its local database. It stores enrollment crops only when explicitly enabled with consent. Training use is separately opt-in. Kiosk video frames are processed in memory. Dataset capture/import stores the selected images, derived crops, provenance, splits and run metadata. Fine-tuned model files are derived from training data and can carry privacy risk.

Use **People → View → Delete data** to fulfill an erasure request after verifying the identity of the requester. The admin action removes the person, their attendance, embeddings, retained crops and copies linked through the enrolled-faces importer. Source folders and archives, independently imported copies, exported reports, backups and trained models require separate operator action. Deletion does not untrain an existing model. Retraining from a corrected dataset may be necessary.

A nonzero retention period in **Settings** expires old enrollment crops and recognition logs. Managed enrolled-face copies linked to those expired crops are also removed. Attendance, embeddings, independently captured or imported datasets and audit entries have separate operator-controlled lifecycles. Wait for dependent jobs to complete or stop them before erasing data.

Set `VISITRACK_ENCRYPTION_KEY` or `VISITRACK_ENCRYPTION_KEY_FILE` to a Fernet key before enrollment or import. New biometric blobs and managed images are encrypted. Existing plaintext rows and files are readable and remain plaintext until rewritten. Names, metadata, reports, logs, backups of plaintext data and model files remain outside blob encryption. Keep the key separate from the data and use system disk encryption as appropriate. Store the key independently of backups and limit who can access either.


To create a keyfile without overwriting an existing key, run the following from the virtual environment, then restrict the file to the account running VisiTrack.

```bash
python -c "from cryptography.fernet import Fernet; f = open('visitrack.key', 'xb'); f.write(Fernet.generate_key()); f.close()"
```

The app sends no telemetry. A browser camera grants access only after browser permission. External requests occur during explicit installation, model or dataset downloads. Keep the source and terms for public or procured datasets. Obtain appropriate consent before biometric attendance, and consider whether employment and local data-protection rules apply. India’s DPDP Act and the EU GDPR may be relevant. This is not legal advice. [India Code](https://www.indiacode.nic.in/indiacode/handle/123456789/22037?view_type=browse), [EU GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj)
