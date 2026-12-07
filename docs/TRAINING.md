# Training and verification

Prepare the official baseline weights in **System**, then import a consented dataset using **Datasets → Import dataset** and run **Preprocess**. Check rejected samples, the identity split and data permissions before training. Use at least six identities with two usable photos each. For real deployment, collect more identities and varied sessions, lighting and poses.

For the web workflow, select **Training → New run**, choose a dataset and the **Small-data fine-tune** preset, then start. **Advanced settings** controls loss, learning rates, augmentation, precision, regularization and early stopping. The job detail page streams history and logs. Stop and Resume use the last completed epoch checkpoint.

## Real CLI fine-tune

From the repository root with the virtual environment activated, use the dataset ID shown in the managed dataset path. If you have already preprocessed it in the UI, start at the YAML step. Adjust environment paths to match your installation.

```bash
export VISITRACK_DATA_DIR="$PWD/data"
export DATASET_ID="<32-character dataset ID>"
python -c 'from training.data import dataset_root, preprocess; import os; preprocess(dataset_root(os.environ["DATASET_ID"]))'
```

Save `run.yaml` with actual paths relative to the repository root.

```yaml
dataset: data/datasets/<32-character dataset ID>
output: data/runs/local-finetune
loss: arcface
epochs: 8
batch_size: 8
head_epochs: 1
late_epochs: 2
warmup_epochs: 1
distillation: 0.35
seed: 42
```

```bash
python -m training.train --config run.yaml
python -m training.train --config run.yaml --resume
```

On Windows, set these environment variables in PowerShell with `$env:VISITRACK_DATA_DIR = "$PWD/data"` and `$env:DATASET_ID = "<id>"`. A web-started run is registered automatically. A CLI run leaves its checkpoint and manifest in the configured output directory.

## Evaluation and activation

Training and validation transforms are independent, and the best checkpoint is selected by validation EER with ROC AUC as a tie-breaker. Early stopping operates on the same scores. The baseline and selected model run on the same untouched test identities. The manifest records config, environment, git commit, split and dataset fingerprint. Each completed epoch persists optimizer and scheduler state.

- **EER** shows the point where false acceptance and false rejection are closest. **TAR at FAR** shows how many genuine matches pass at a prescribed false acceptance rate. Use the displayed pair counts to judge how much precision the sample supports.
- The Models page can evaluate against held-out dataset identities, official LFW pairs, or the local consented gallery. Local evaluation creates separate gallery and probe samples and reports mean-embedding performance alongside the configured scoring strategy. LFW reports coverage per fold, pooled ROC and cross-validated accuracy when all official pairs are available.
- Calibrating a model saves the threshold, ROC and operating FAR and FRR for the chosen scoring strategy. Recalibrate after changing the strategy. The manual threshold override takes precedence.
- Promotion usually requires lower test EER and ROC AUC at least as high as baseline. An audited override is available. The model switch commits after the gallery is re-embedded. People without stored, consented crops have to re-enroll.

## Synthetic check

```bash
python -m training.train --smoke --output data/runs/smoke
```

This exercises the real trainer and verification code with a tiny network and generated images. It cannot measure real-world recognition performance. Run it through the web app only in isolated mock mode.
