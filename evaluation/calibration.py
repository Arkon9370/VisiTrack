"""
evaluation/calibration.py
--------------------------
Face-verification threshold calibration: turns a set of genuine (same
identity) and impostor (different identity) cosine-similarity scores into
an ROC curve, AUC, EER, and a recommended operating threshold.

This module contains the *math* and is fully real/tested. It does NOT ship
with, or fabricate, pre-computed genuine/impostor scores for VisiTrack's
model — no evaluation dataset has been run through the pipeline in this
repo. To actually calibrate:

    python -m evaluation.calibration \
        --gallery-dir /path/to/enrolled_users \
        --probe-dir   /path/to/held_out_probe_images \
        --out         evaluation/results/calibration.json

which will embed every image with the real `FaceEmbedder`, build genuine
and impostor pair similarity distributions, and write real numbers to
`evaluation/results/`. Until that is run against real data, any threshold
in this project is a *default*, not a *calibrated* value.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    thresholds: list[float]
    far: list[float]          # false acceptance rate at each threshold
    frr: list[float]          # false rejection rate at each threshold
    roc_auc: float
    eer: float
    eer_threshold: float
    recommended_threshold: float
    n_genuine_pairs: int
    n_impostor_pairs: int

    def to_dict(self) -> dict:
        return {
            "thresholds": self.thresholds,
            "far": self.far,
            "frr": self.frr,
            "roc_auc": self.roc_auc,
            "eer": self.eer,
            "eer_threshold": self.eer_threshold,
            "recommended_threshold": self.recommended_threshold,
            "tar_at_far_1e2": max(1 - frr for far, frr in zip(self.far, self.frr, strict=True) if far <= 0.01),
            "tar_at_far_1e3": max(1 - frr for far, frr in zip(self.far, self.frr, strict=True) if far <= 0.001),
            "operating_far": self.far[self.thresholds.index(self.recommended_threshold)],
            "operating_frr": self.frr[self.thresholds.index(self.recommended_threshold)],
            "n_genuine_pairs": self.n_genuine_pairs,
            "n_impostor_pairs": self.n_impostor_pairs,
        }


def compute_far_frr(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    n_thresholds: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sweep thresholds across the observed score range and compute, at each:
      FAR = fraction of impostor pairs with similarity >= threshold (falsely accepted)
      FRR = fraction of genuine pairs with similarity <  threshold (falsely rejected)
    """
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        raise ValueError("Need at least one genuine and one impostor score to calibrate.")

    genuine = np.sort(np.asarray(genuine_scores, dtype=np.float64))
    impostor = np.sort(np.asarray(impostor_scores, dtype=np.float64))
    points = np.unique(np.concatenate((genuine, impostor)))
    if not np.isfinite(points).all():
        raise ValueError("Verification scores must be finite")
    thresholds = np.append(points, np.nextafter(points[-1], np.inf))
    far = 1 - np.searchsorted(impostor, thresholds, side="left") / len(impostor)
    frr = np.searchsorted(genuine, thresholds, side="left") / len(genuine)
    return thresholds, far, frr


def compute_roc_auc(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> float:
    """Return the probability that a genuine pair outranks an impostor, with half credit for ties."""
    if not len(genuine_scores) or not len(impostor_scores):
        return float("nan")
    negatives = np.sort(impostor_scores)
    left = np.searchsorted(negatives, genuine_scores, side="left")
    right = np.searchsorted(negatives, genuine_scores, side="right")
    return float(np.mean((left + right) / (2 * len(negatives))))


def find_eer(thresholds: np.ndarray, far: np.ndarray, frr: np.ndarray) -> tuple[float, float]:
    """Equal Error Rate: the point where FAR and FRR curves cross (or are closest)."""
    diffs = np.abs(far - frr)
    idx = int(np.argmin(diffs))
    eer = float((far[idx] + frr[idx]) / 2)
    return eer, float(thresholds[idx])


def calibrate(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    target: str = "eer",
    target_far: float = 0.01,
) -> CalibrationResult:
    """
    Parameters
    ----------
    genuine_scores, impostor_scores : np.ndarray
        Cosine similarities for same-identity and different-identity pairs.
    target : {"eer"}
        Strategy for picking the recommended threshold. Currently only EER
        (equal-error-rate point) is implemented; a deployment that cares
        much more about one error type than the other should instead pick
        an explicit operating point off the returned FAR/FRR arrays.
    """
    thresholds, far, frr = compute_far_frr(genuine_scores, impostor_scores)
    auc = compute_roc_auc(genuine_scores, impostor_scores)
    eer, eer_threshold = find_eer(thresholds, far, frr)

    if target == "eer":
        recommended = eer_threshold
    elif target == "far" and 0 <= target_far <= 1:
        recommended = float(thresholds[np.flatnonzero(far <= target_far)[0]])
    else:
        raise ValueError(f"Unsupported calibration target: {target}")

    return CalibrationResult(
        thresholds=thresholds.tolist(),
        far=far.tolist(),
        frr=frr.tolist(),
        roc_auc=auc,
        eer=eer,
        eer_threshold=eer_threshold,
        recommended_threshold=recommended,
        n_genuine_pairs=len(genuine_scores),
        n_impostor_pairs=len(impostor_scores),
    )


# ---------------------------------------------------------------------------
# Dataset-driven CLI: embeds real images and builds real pair distributions.
# Requires the ML extras (torch, facenet-pytorch) to be installed.
# ---------------------------------------------------------------------------

def _load_identity_embeddings(root: Path, embedder) -> dict[str, list[np.ndarray]]:
    """`root` is an ImageFolder-style directory: root/<identity>/*.jpg"""
    from PIL import Image

    result: dict[str, list[np.ndarray]] = {}
    for identity_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        embeddings = []
        for img_path in sorted(identity_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = Image.open(img_path)
            emb = embedder.embed_image(img)
            if emb is not None:
                embeddings.append(emb.numpy() if hasattr(emb, "numpy") else np.asarray(emb))
            else:
                logger.warning("No face detected, skipping %s", img_path)
        if embeddings:
            result[identity_dir.name] = embeddings
    return result


def _pairwise_scores(by_identity: dict[str, list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    genuine, impostor = [], []
    identities = list(by_identity.keys())
    for _identity, embs in by_identity.items():
        for a, b in combinations(embs, 2):
            genuine.append(float(np.dot(a, b)))
    for i, id_a in enumerate(identities):
        for id_b in identities[i + 1 :]:
            for a in by_identity[id_a]:
                for b in by_identity[id_b]:
                    impostor.append(float(np.dot(a, b)))
    return np.array(genuine), np.array(impostor)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the face-match threshold from real data.")
    parser.add_argument("--data-dir", type=Path, required=True, help="ImageFolder root: <id>/*.jpg")
    parser.add_argument("--out", type=Path, default=Path("evaluation/results/calibration.json"))
    args = parser.parse_args()

    from core.embedder import FaceEmbedder  # local import: requires torch

    logging.basicConfig(level=logging.INFO)
    embedder = FaceEmbedder()
    by_identity = _load_identity_embeddings(args.data_dir, embedder)
    if len(by_identity) < 2:
        raise SystemExit("Need at least 2 identities with detected faces to compute impostor pairs.")

    genuine, impostor = _pairwise_scores(by_identity)
    result = calibrate(genuine, impostor)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result.to_dict(), indent=2))
    logger.info(
        "Calibration complete: EER=%.4f at threshold=%.4f (AUC=%.4f, %d genuine / %d impostor pairs). Written to %s",
        result.eer,
        result.eer_threshold,
        result.roc_auc,
        result.n_genuine_pairs,
        result.n_impostor_pairs,
        args.out,
    )


if __name__ == "__main__":
    main()
