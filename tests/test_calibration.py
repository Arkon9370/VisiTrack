from __future__ import annotations

import numpy as np
import pytest

from evaluation.calibration import calibrate, compute_far_frr, compute_roc_auc


def test_perfectly_separated_scores_give_zero_eer_and_auc_one():
    genuine = np.array([0.9, 0.95, 0.99, 0.85])
    impostor = np.array([0.1, 0.2, 0.05, 0.15])

    result = calibrate(genuine, impostor)
    assert result.eer == pytest.approx(0.0, abs=1e-6)
    assert result.roc_auc == pytest.approx(1.0, abs=1e-6)
    assert result.n_genuine_pairs == 4
    assert result.n_impostor_pairs == 4


def test_fully_overlapping_scores_give_high_error():
    rng = np.random.default_rng(0)
    genuine = rng.normal(0.5, 0.1, 500)
    impostor = rng.normal(0.5, 0.1, 500)

    result = calibrate(genuine, impostor)
    # Identical distributions -> AUC should be close to chance (0.5) and EER
    # meaningfully above zero. Loose bounds since this is randomly sampled.
    assert 0.35 < result.roc_auc < 0.65
    assert result.eer > 0.25


def test_far_frr_monotonic_directions():
    genuine = np.array([0.6, 0.7, 0.8])
    impostor = np.array([0.2, 0.3, 0.4])
    thresholds, far, frr = compute_far_frr(genuine, impostor, n_thresholds=50)

    # As threshold increases, FAR should be non-increasing and FRR non-decreasing.
    assert np.all(np.diff(far) <= 1e-9)
    assert np.all(np.diff(frr) >= -1e-9)


def test_roc_auc_matches_known_property():
    # AUC should equal P(genuine > impostor) for a random pair; verify by
    # brute-force enumeration on a small example.
    genuine = np.array([0.8, 0.6])
    impostor = np.array([0.5, 0.7])
    auc = compute_roc_auc(genuine, impostor)

    pairs = [(g, i) for g in genuine for i in impostor]
    brute_force_auc = sum(1 for g, i in pairs if g > i) / len(pairs)
    assert auc == pytest.approx(brute_force_auc, abs=1e-6)


def test_calibrate_raises_on_empty_scores():
    with pytest.raises(ValueError):
        calibrate(np.array([]), np.array([0.5]))


def test_calibrate_unsupported_target_raises():
    with pytest.raises(ValueError):
        calibrate(np.array([0.9]), np.array([0.1]), target="not_a_real_target")


def test_tied_scores_and_far_operating_point():
    positive = np.array([0.2, 0.8, 0.8], dtype=np.float32)
    negative = np.array([0.2, 0.6, 0.8], dtype=np.float32)
    assert compute_roc_auc(positive, negative) == pytest.approx(0.611111111)
    chosen = calibrate(positive, negative, target="far", target_far=0).to_dict()
    assert chosen["operating_far"] == 0
    assert chosen["operating_frr"] == 1
