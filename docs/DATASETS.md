# Datasets

This document explains how to prepare datasets, record their provenance, and check whether a source is appropriate for training or evaluation.

## Table of contents

1. [Import formats](#import-formats)
2. [Preprocessing and consent](#preprocessing-and-consent)
3. [Public dataset availability and terms](#public-dataset-availability-and-terms)
4. [Kaggle imports](#kaggle-imports)
5. [Related documents](#related-documents)

## Import formats

Open **Datasets** and select **Import dataset** for a folder path on the server or a ZIP. A ZIP may have a single wrapper folder. Within the dataset root, use one directory per identity and put JPEG, PNG or WebP files directly inside it. Record source, permission and consent conditions in the provenance field.

```text
dataset-id/
  raw/
  aligned/
  meta.json
  splits.json
```

## Preprocessing and consent

The runtime stores managed datasets under `VISITRACK_DATA_DIR/datasets`. Preprocessing runs MTCNN once per cached image, corrects modest eye-line roll and crops to the same input size as inference. It records invalid images, undetected faces and duplicate rejections. Exact duplicates and near-identical crops under the difference-hash rule are excluded before splitting. This heuristic can miss duplicates or reject genuinely distinct images. Check that a person has only one identity label. At least six identities with two usable samples each are required for training, validation and test partitions.

Webcam data capture records consent on each saved sample. The enrolled-faces source uses only active people with stored crops and separate training consent. Opting out or erasing a person removes linked copies in datasets. Folder and ZIP imports preserve source metadata, but the operator must map and remove any independently imported copies.

## Public dataset availability and terms

Checked 7 December 2026. The app does not bundle public face datasets. Confirm access, licence conditions, and participant permissions for each intended use.

| Dataset | Status and app path |
| --- | --- |
| **Labeled Faces in the Wild (LFW)** | The original UMass site could not be reached during verification. Scikit-learn documents the official 10-fold pairs protocol. Image redistribution and deployment permission are to be confirmed. Supply lawfully obtained images and the official `pairs.txt`, and choose **LFW official-pairs evaluation**. LFW is excluded from training. [Scikit-learn protocol](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_pairs.html) |
| **CASIA-WebFace** | The authors describe the original dataset in their paper. A current official download and the dataset’s use terms are to be confirmed. Use a supplied local folder only if its provenance and permissions are established. [CASIA paper](https://arxiv.org/abs/1411.7923) |
| **VGGFace2** | Oxford explicitly says its dataset downloads are no longer available on its site. Use a lawfully supplied folder if applicable. Baseline VGGFace2 pretraining overlaps this dataset, so do not use it to claim independent model performance. [Oxford VGGFace2 page](https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/) |
| **MS-Celeb-1M and Glint360K** | Microsoft removed MS-Celeb-1M. InsightFace states Glint360K is available for non-commercial research only. No automatic mirror is configured. [GAO report overview](https://www.gao.gov/products/gao-20-522), [full GAO report PDF](https://www.gao.gov/assets/gao-20-522/gao-20-522.pdf), [InsightFace dataset terms](https://github.com/deepinsight/insightface/tree/master/recognition/partial_fc#4-download) |
| **Indian-face research option** | IIIT Sri City’s IIITS_MFace agreement limits use to research and teaching. Request access and check eligibility with the authors. Local consented samples are the deployment option when suitable rights cannot be verified. [IIITS_MFace agreement](https://profile.iiita.ac.in/srdubey/Docs/Agreement_IIITS_MFace_Dataset.pdf) |

## Kaggle imports

For an authorized **Kaggle** download, install the optional Kaggle CLI and put its configuration under `VISITRACK_DATA_DIR/kaggle`. Supply the exact `owner/dataset` identifier and confirm the dataset terms. Folder and ZIP import need no account. An end-to-end Kaggle download is to be confirmed. [Kaggle CLI authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)

## Related documents

- [Dataset workflow](../README.md#prepare-a-dataset-and-evaluate-a-model)
- [Privacy](../PRIVACY.md)
- [Training and verification](TRAINING.md)
