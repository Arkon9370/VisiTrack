"""
evaluation/benchmark.py
------------------------
Measures ACTUAL wall-clock latency/throughput of the recognition pipeline
stages on whatever hardware this is run on. Writes real numbers to
evaluation/results/benchmark.json — never hard-code a number here.

Usage:
    python -m evaluation.benchmark --n 50

Requires the ML extras (torch, facenet-pytorch) installed, since it
exercises the real detector/embedder. If they are not installed, this
script will raise ImportError rather than fabricate numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np


def _timed(fn, *args, **kwargs) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms, result


def _summ(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {"n": 0}
    sorted_s = sorted(samples_ms)
    p95_idx = min(len(sorted_s) - 1, int(0.95 * len(sorted_s)))
    return {
        "n": len(samples_ms),
        "mean_ms": mean(samples_ms),
        "median_ms": median(samples_ms),
        "p95_ms": sorted_s[p95_idx],
        "stddev_ms": pstdev(samples_ms) if len(samples_ms) > 1 else 0.0,
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
    }


def run_benchmark(n: int = 50, image_size: int = 640) -> dict:
    from PIL import Image

    from core.detector import FaceDetector
    from core.embedder import FaceEmbedder
    from core.matcher import BruteForceIndex

    # Synthetic RGB noise images stand in for real webcam frames purely to
    # exercise the detector/embedder call path and measure wall-clock cost;
    # since they contain no real face, detection will legitimately return
    # None for most/all of them. This benchmark therefore measures
    # detector-call and embedder-call latency, NOT end-to-end recognition
    # accuracy — pair it with real enrolled images for a realistic
    # detect-success-rate number.
    rng = np.random.default_rng(42)
    images = [
        Image.fromarray(rng.integers(0, 255, (image_size, image_size, 3), dtype=np.uint8))
        for _ in range(n)
    ]

    detector = FaceDetector()
    embedder = FaceEmbedder(detector=detector)

    detect_times, embed_times = [], []
    for img in images:
        t, _ = _timed(detector.detect, img)
        detect_times.append(t)
    for img in images:
        t, _ = _timed(embedder.embed_image, img)
        embed_times.append(t)

    # Vector-search benchmark against a synthetic gallery of random unit
    # vectors (this part is a valid measurement regardless of face content).
    index = BruteForceIndex(dim=embedder.EMBEDDING_DIM)
    for i in range(1000):
        vec = rng.normal(size=embedder.EMBEDDING_DIM).astype("float32")
        index.add(f"user_{i}", vec)
    query = rng.normal(size=embedder.EMBEDDING_DIM).astype("float32")
    search_times = []
    for _ in range(n):
        t, _ = _timed(index.search, query, 5)
        search_times.append(t)

    return {
        "meta": {
            "n_samples": n,
            "image_size": image_size,
            "device": str(embedder.device),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "model_version": embedder.model_version,
            "note": "Synthetic noise images used to measure call-path latency; "
            "not a face-detection accuracy benchmark. Gallery size for vector "
            "search: 1000 synthetic embeddings.",
        },
        "detector_detect_ms": _summ(detect_times),
        "embedder_embed_image_ms": _summ(embed_times),
        "brute_force_search_ms_gallery_1000": _summ(search_times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark real pipeline latency on this machine.")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("evaluation/results/benchmark.json"))
    args = parser.parse_args()

    results = run_benchmark(n=args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
