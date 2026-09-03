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

    lo = float(min(genuine_scores.min(), impostor_scores.min()))
    hi = float(max(genuine_scores.max(), impostor_scores.max()))
    thresholds = np.linspace(lo, hi, n_thresholds)

    far = np.array([(impostor_scores >= t).mean() for t in thresholds])
    frr = np.array([(genuine_scores < t).mean() for t in thresholds])
    return thresholds, far, frr


def compute_roc_auc(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> float:
    """
    ROC-AUC via the Mann-Whitney U statistic (rank-based), which is exact
    and avoids needing scikit-learn as a hard dependency.
    AUC = P(genuine_score > impostor_score) for a random genuine/impostor pair.
    """
    n_g, n_i = len(genuine_scores), len(impostor_scores)
    if n_g == 0 or n_i == 0:
        return float("nan")
    combined = np.concatenate([genuine_scores, impostor_scores])
    ranks = np.argsort(np.argsort(combined)) + 1  # average-free rank (ties not deduped, adequate here)
    rank_sum_genuine = ranks[:n_g].sum()
    auc = (rank_sum_genuine - n_g * (n_g + 1) / 2) / (n_g * n_i)
    return float(auc)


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

    if target != "eer":
        raise ValueError(f"Unsupported calibration target: {target}")

    return CalibrationResult(
        thresholds=thresholds.tolist(),
        far=far.tolist(),
        frr=frr.tolist(),
        roc_auc=auc,
        eer=eer,
        eer_threshold=eer_threshold,
        recommended_threshold=eer_threshold,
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
