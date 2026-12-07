"""Verification metrics and explicitly labelled pair protocols."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .calibration import calibrate


def fit_scores(genuine: list[float], impostor: list[float], target: str = "eer", far: float = 0.01) -> dict:
    result = calibrate(np.asarray(genuine), np.asarray(impostor), target, far).to_dict()
    if len(result["thresholds"]) > 600:
        indices = np.unique(np.linspace(0, len(result["thresholds"]) - 1, 600).astype(int))
        for key in ("thresholds", "far", "frr"):
            result[key] = [result[key][i] for i in indices]
    return result


def pair_scores(labels: list[str], vectors: list[np.ndarray]) -> tuple[list[float], list[float]]:
    if len(labels) > 4000:
        raise ValueError("Use at most 4000 evaluation images for exhaustive pairing")
    matrix = np.stack(vectors)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-10)
    ids = np.asarray(labels)
    genuine: list[float] = []
    impostor: list[float] = []
    for i in range(len(labels) - 1):
        same = ids[i + 1:] == ids[i]
        scores = np.clip(matrix[i + 1:] @ matrix[i], -1, 1)
        genuine.extend(scores[same].tolist())
        impostor.extend(scores[~same].tolist())
    return genuine, impostor


def gallery_scores(
    labels: list[str], vectors: list[np.ndarray], strategy: str, top_k: int,
) -> tuple[list[float], list[float]]:
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for label, vector in zip(labels, vectors, strict=True):
        groups[label].append(vector / max(np.linalg.norm(vector), 1e-10))
    galleries = {}
    for label, values in groups.items():
        samples = np.stack(values[::2])
        if strategy == "mean":
            center = samples.mean(axis=0, keepdims=True)
            samples = center / np.linalg.norm(center, axis=1, keepdims=True).clip(1e-10)
        galleries[label] = samples
    genuine: list[float] = []
    impostor: list[float] = []
    for label, values in groups.items():
        for probe in values[1::2]:
            for identity, samples in galleries.items():
                scores = np.sort(samples @ probe)
                count = top_k if strategy == "top_k" else 1
                (genuine if identity == label else impostor).append(float(np.clip(scores[-count:].mean(), -1, 1)))
    return genuine, impostor


def lfw_scores(path: Path, embeddings: dict[str, np.ndarray]) -> tuple[list[float], list[float], dict]:
    """Read the original LFW pairs.txt protocol and preserve coverage per fold."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines.pop(0).split()
    if len(header) != 2:
        raise ValueError("Supply the official LFW 10-fold pairs.txt file")
    folds, pairs_per_class = map(int, header)
    if folds != 10 or pairs_per_class != 300 or len(lines) != folds * pairs_per_class * 2:
        raise ValueError("The official LFW pairs file should contain 10 folds of 600 pairs")
    genuine: list[float] = []
    impostor: list[float] = []
    counts: list[int] = []
    fold_scores: list[tuple[list[float], list[float]]] = []
    for fold in range(folds):
        first_genuine, first_impostor = len(genuine), len(impostor)
        available = 0
        for line in lines[fold * pairs_per_class * 2:(fold + 1) * pairs_per_class * 2]:
            row = line.split()
            if len(row) == 3:
                first, i, j = row
                second = first
                scores = genuine
            elif len(row) == 4:
                first, i, second, j = row
                scores = impostor
            else:
                raise ValueError("Invalid official-pair row")
            a = embeddings.get(f"{first}/{first}_{int(i):04d}")
            b = embeddings.get(f"{second}/{second}_{int(j):04d}")
            if a is not None and b is not None:
                scores.append(float(np.clip(np.dot(a, b), -1, 1)))
                available += 1
        counts.append(available)
        fold_scores.append((genuine[first_genuine:], impostor[first_impostor:]))
    details: dict = {"fold_pair_counts": counts, "expected_pairs": len(lines), "pooled_roc": True}
    if all(count == pairs_per_class * 2 for count in counts):
        accuracies = []
        for holdout, (test_genuine, test_impostor) in enumerate(fold_scores):
            train_genuine = np.asarray([s for i, (pos, _) in enumerate(fold_scores) if i != holdout for s in pos])
            train_impostor = np.asarray([s for i, (_, neg) in enumerate(fold_scores) if i != holdout for s in neg])
            score = calibrate(train_genuine, train_impostor)
            index = int(np.argmin(np.asarray(score.far) + np.asarray(score.frr)))
            threshold = score.thresholds[index]
            accuracy = (np.sum(np.asarray(test_genuine) >= threshold)
                        + np.sum(np.asarray(test_impostor) < threshold)) / (2 * pairs_per_class)
            accuracies.append(float(accuracy))
        details["cross_validated_accuracy"] = float(np.mean(accuracies))
        details["cross_validated_fold_accuracies"] = accuracies
    return genuine, impostor, details


def issue_metrics(labels: list[str], vectors: list[np.ndarray], protocol: str) -> dict:
    genuine, impostor = pair_scores(labels, vectors)
    return {"protocol": protocol, **fit_scores(genuine, impostor)}


def baseline_wins(candidate: dict, baseline: dict) -> bool:
    return candidate["eer"] < baseline["eer"] and candidate["roc_auc"] >= baseline["roc_auc"]
