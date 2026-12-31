"""Measure the baseline on Labeled Faces in the Wild, using the app's own scoring and enrollment rules.

    python -m evaluation.lfw --images lfw/ --pairs pairs.txt --cache lfw.npz

Reports three things:
  verification  the official 10-fold pairs protocol
  attendance    people enrolled with seven photos, then probed with new photos of
                themselves and with photos of thousands of people who never enrolled
  enrollment    how often the mixed-person and duplicate-person checks are right

`--images` is the extracted original LFW release (one folder per person). Embedding
took about 40 minutes on a busy laptop GPU, and `--cache` keeps the result for later runs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.config import settings

from .protocols import lfw_scores

ENROLLED_PHOTOS = 7
PHOTOS_PER_PERSON = 12
TOP_K = 3  # the app default for the top_k strategy
THRESHOLDS = (0.60, 0.65, 0.70, 0.72, 0.75, 0.80)
MIXED_LIMITS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def person_of(key: str) -> str:
    return key.rsplit("/", 1)[0]


def wanted_images(images: Path, pairs: Path) -> list[Path]:
    """Every image the official pairs use, plus twelve photos of anyone who has that many."""
    wanted: set[Path] = set()
    for row in (line.split() for line in pairs.read_text(encoding="utf-8").splitlines()[1:]):
        entries = [(row[0], row[1]), (row[0], row[2])] if len(row) == 3 else [(row[0], row[1]), (row[2], row[3])]
        wanted |= {images / name / f"{name}_{int(number):04d}.jpg" for name, number in entries}
    for person in (path for path in images.iterdir() if path.is_dir()):
        photos = sorted(person.glob("*.jpg"))
        if len(photos) >= PHOTOS_PER_PERSON:
            wanted |= set(photos[:PHOTOS_PER_PERSON])
    return sorted(wanted)


def embed(paths: list[Path]) -> dict[str, np.ndarray]:
    from PIL import Image

    from core.detector import FaceDetector
    from core.embedder import FaceEmbedder

    detector = FaceDetector()
    embedder = FaceEmbedder(detector=detector)
    vectors = {}
    for index, path in enumerate(paths, 1):
        crop = detector.observe(Image.open(path).convert("RGB")).crop
        if crop is not None:
            vectors[f"{path.parent.name}/{path.stem}"] = embedder.embed_tensor(crop).cpu().numpy()
        if index % 500 == 0:
            print(f"{index}/{len(paths)} images", flush=True)
    return vectors


def person_score(photos: np.ndarray, probes: np.ndarray, strategy: str) -> np.ndarray:
    """Score probes against one person's photos the way the kiosk does."""
    if strategy == "mean":
        center = photos.mean(axis=0)
        return probes @ (center / np.linalg.norm(center))
    scores = np.sort(probes @ photos.T, axis=1)
    return scores[:, -(TOP_K if strategy == "top_k" else 1):].mean(axis=1)


def attendance(people: dict[str, np.ndarray], strangers: np.ndarray, strategy: str) -> list[dict]:
    names = list(people)
    probes = np.concatenate([people[name][ENROLLED_PHOTOS:] for name in names])
    owner = np.repeat(np.arange(len(names)), [len(people[name]) - ENROLLED_PHOTOS for name in names])
    enrolled = [people[name][:ENROLLED_PHOTOS] for name in names]
    own = np.stack([person_score(photos, probes, strategy) for photos in enrolled], axis=1)
    other = np.stack([person_score(photos, strangers, strategy) for photos in enrolled], axis=1)
    best = own.argmax(axis=1)
    return [{
        "threshold": threshold,
        "recognised": float(((own.max(axis=1) >= threshold) & (best == owner)).mean()),
        "named_as_someone_else": float(((own.max(axis=1) >= threshold) & (best != owner)).mean()),
        "strangers_accepted": float((other.max(axis=1) >= threshold).mean()),
    } for threshold in THRESHOLDS]


def enrollment(people: dict[str, np.ndarray], seed: int = 42) -> dict:
    from backend.recognition_service import unlike_the_rest

    rng = np.random.default_rng(seed)
    names = list(people)
    pairs = [(name, names[other]) for i, name in enumerate(names)
             for other in rng.choice([j for j in range(len(names)) if j != i], 5, replace=False)]
    half = ENROLLED_PHOTOS // 2 + 1
    rows = []
    for limit in MIXED_LIMITS:
        def flagged(photos: np.ndarray, limit: float = limit) -> bool:
            return bool(unlike_the_rest(list(photos), limit))
        rows.append({
            "limit": limit,
            "one_person_refused": float(np.mean([flagged(people[name][:ENROLLED_PHOTOS]) for name in names])),
            "one_wrong_photo_caught": float(np.mean([
                flagged(np.concatenate([people[a][:ENROLLED_PHOTOS - 1], people[b][:1]])) for a, b in pairs])),
            "half_and_half_caught": float(np.mean([
                flagged(np.concatenate([people[a][:half], people[b][:ENROLLED_PHOTOS - half]])) for a, b in pairs])),
        })

    def matches(photos: np.ndarray, gallery: np.ndarray) -> bool:
        hits = (photos @ gallery.T).max(axis=1) >= settings.face_match_threshold
        return 2 * int(hits.sum()) >= len(photos)

    again = {name: people[name][ENROLLED_PHOTOS:] for name in names}
    return {
        "same_photo_set": rows,
        "duplicate_person_caught": float(np.mean([matches(again[n], people[n][:ENROLLED_PHOTOS]) for n in names])),
        "different_person_flagged": float(np.mean([
            any(matches(again[n], people[m][:ENROLLED_PHOTOS]) for m in names if m != n) for n in names])),
    }


def measure(vectors: dict[str, np.ndarray], pairs: Path) -> dict:
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for key in sorted(vectors):
        grouped[person_of(key)].append(vectors[key])
    people = {name: np.stack(photos[:PHOTOS_PER_PERSON]) for name, photos in grouped.items()
              if len(photos) >= PHOTOS_PER_PERSON}
    strangers = np.stack([vector for name, photos in grouped.items() if name not in people for vector in photos])
    _genuine, _impostor, details = lfw_scores(pairs, vectors)
    folds = details.get("cross_validated_fold_accuracies")
    return {
        "verification": {
            "pairs_scored": sum(details["fold_pair_counts"]),
            "expected_pairs": details["expected_pairs"],
            "accuracy": details.get("cross_validated_accuracy"),
            "standard_error": float(np.std(folds, ddof=1) / np.sqrt(len(folds))) if folds else None,
        },
        "attendance": {
            "people_enrolled": len(people),
            "own_photos": sum(len(photos) - ENROLLED_PHOTOS for photos in people.values()),
            "stranger_photos": len(strangers),
            **{strategy: attendance(people, strangers, strategy) for strategy in ("max", "top_k", "mean")},
        },
        "enrollment": enrollment(people),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the baseline on LFW.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="npz file for the embeddings, created if missing")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.cache and args.cache.is_file():
        stored = np.load(args.cache)
        vectors = dict(zip(stored["key"].tolist(), stored["embedding"], strict=True))
    else:
        vectors = embed(wanted_images(args.images, args.pairs))
        if args.cache:
            np.savez(args.cache, key=list(vectors), embedding=np.stack(list(vectors.values())))
    report = json.dumps(measure(vectors, args.pairs), indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
