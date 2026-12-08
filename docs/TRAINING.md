# Training and verification

This document explains how to prepare a dataset, train a model in the browser or CLI, and evaluate a candidate before activation.

## Table of contents

1. [Browser training workflow](#browser-training-workflow)
2. [CLI fine-tuning](#cli-fine-tuning)
3. [Evaluation and activation](#evaluation-and-activation)
4. [Synthetic check](#synthetic-check)
5. [Related documents](#related-documents)

## Browser training workflow

Prepare the official baseline weights in **System**. Open **Datasets**, select **Import dataset**, and run **Preprocess** after importing a consented dataset. Check rejected samples, the identity split and data permissions before training. Use at least six identities with two usable photos each. For real deployment, collect more identities and varied sessions, lighting and poses.

1. Open **Training**, select **New run**, and select a dataset and the **Small-data fine-tune** preset.
2. Use **Advanced settings** to set loss, learning rates, augmentation, precision, regularization, and early stopping.
3. Start the run. The job detail page streams history and logs. Use **Stop job** to stop the run and **Resume run** when available. The checkpoint follows the last completed epoch.

## CLI fine-tuning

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

## Related documents

- [Dataset preparation and source terms](DATASETS.md)
- [Architecture](ARCHITECTURE.md)
- [Browser training and model workflow](../README.md#prepare-a-dataset-and-evaluate-a-model)
