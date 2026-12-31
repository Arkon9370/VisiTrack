# Training and verification

This document explains how to prepare a dataset, train a model in the browser or CLI, and evaluate a candidate before activation.

## Table of contents

1. [Browser training workflow](#browser-training-workflow)
2. [CLI fine-tuning](#cli-fine-tuning)
3. [Evaluation and activation](#evaluation-and-activation)
4. [Accuracy on LFW](#accuracy-on-lfw)
5. [Synthetic check](#synthetic-check)
6. [Related documents](#related-documents)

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

## Accuracy on LFW

Measured on 23 December 2026 with the baseline weights on an RTX 4050 laptop GPU.

**Verification.** The official 10-fold protocol over all 6,000 pairs gives 99.33% accuracy with a standard error of 0.11%. The earlier rule, which picked the largest face box, gave 96.18% on the same images because it often chose a bystander.

**Attendance.** 127 people were enrolled with seven photos each. Five further photos of each person (635) and 6,818 photos of people who never enrolled were compared with that gallery, one photo at a time, using the default `max` strategy.

| Threshold | Recognised | Named as someone else | Strangers accepted |
| --- | --- | --- | --- |
| 0.60 | 98.6% | 0.5% | 12.7% |
| 0.65 | 98.0% | 0.3% | 4.5% |
| 0.70 | 96.2% | 0.3% | 1.5% |
| **0.72 (default)** | **95.3%** | **0.3%** | **0.9%** |
| 0.75 | 91.8% | 0.3% | 0.4% |
| 0.80 | 80.3% | 0.2% | 0.1% |

At 0.72 the `mean` strategy recognises the same 95.3% and accepts 0.4% of strangers. The chance of accepting a stranger grows with the number of people enrolled.

**Enrollment checks.** At the default `ENROLLMENT_MIN_SIMILARITY` of 0.50, 99.2% of sets containing one wrong person's photo and 99.5% of sets split between two people were refused. 4 of 127 genuine sets (3.1%) were also refused. Enrolling a person a second time was caught for 98.4% of people, and 3.9% were wrongly flagged as already enrolled. The operator can confirm that such a person is someone else.

**Limits.** LFW holds press photos of public figures, with the person near the centre of the frame. It says little about a webcam in poor light, and its lack of balance across age, gender and ethnicity means it cannot show that accuracy is equal between groups. Some of its people may also appear in VGGFace2, which the weights were trained on. The photo quality checks, five-frame vote and head turn were not applied here.

To repeat it, extract the original LFW images and download `pairs.txt`. The first run took about 40 minutes on a busy laptop GPU. Later runs reuse the cache.

```bash
python -m evaluation.lfw --images /path/to/lfw --pairs /path/to/pairs.txt --cache lfw.npz --output lfw.json
```

## Synthetic check

```bash
python -m training.train --smoke --output data/runs/smoke
```

This exercises the real trainer and verification code with a tiny network and generated images. It cannot measure real-world recognition performance. Run it through the web app only in isolated mock mode.

## Related documents

- [Dataset preparation and source terms](DATASETS.md)
- [Architecture](ARCHITECTURE.md)
- [Browser training and model workflow](../README.md#prepare-a-dataset-and-evaluate-a-model)
