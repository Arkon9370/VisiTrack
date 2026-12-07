"""Managed identity folders, preprocessing artifacts, and reproducible splits."""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.recognition_service import crop_bytes, get_detector
from backend.runtime import seal, unseal
from core.config import settings

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE = 16 * 1024 * 1024
MAX_ARCHIVE = 3 * 1024**3


def dataset_root(dataset_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", dataset_id):
        raise ValueError("Invalid dataset identifier")
    return settings.data_dir / "datasets" / dataset_id


def write_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        json.dump(data, output, indent=2, ensure_ascii=False, allow_nan=False)
    Path(output.name).replace(path)


def metadata(root: Path) -> dict:
    return json.loads((root / "meta.json").read_text(encoding="utf-8"))


def dataset_digest(rows: list[dict]) -> str:
    content = sorted((row["identity"], row["id"], row["sha256"]) for row in rows)
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def image_bytes(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE:
        raise ValueError("Image exceeds 16 MiB")
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("Image exceeds 16 megapixels")
        from PIL import ImageOps

        return ImageOps.exif_transpose(image).convert("RGB")


def folder_items(folder: Path):
    if not folder.is_dir():
        raise ValueError("Choose a folder with one subdirectory per identity")
    for identity in sorted(folder.iterdir()):
        if identity.is_symlink() or not identity.is_dir() or identity.name.startswith("."):
            continue
        for path in sorted(identity.iterdir()):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUFFIXES:
                with path.open("rb") as source:
                    yield identity.name, path.name, source.read(MAX_IMAGE + 1), {}


def zip_items(source: BinaryIO | Path):
    with ZipFile(source) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        if len(files) > 500_000 or sum(item.file_size for item in files) > MAX_ARCHIVE:
            raise ValueError("ZIP exceeds the dataset import limit")
        selected = []
        for member in files:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename or ":" in member.filename:
                raise ValueError("ZIP contains an unsafe path")
            if path.suffix.lower() in SUFFIXES and not any(part.startswith(".") for part in path.parts):
                selected.append((path, member))
        common_wrapper = (
            bool(selected) and all(len(path.parts) == 3 for path, _ in selected)
            and len({path.parts[0] for path, _ in selected}) == 1
        )
        for path, member in selected:
            if len(path.parts) != (3 if common_wrapper else 2):
                raise ValueError("ZIP images must use identity/image.jpg layout")
            with archive.open(member) as handle:
                yield path.parent.name, path.name, handle.read(MAX_IMAGE + 1), {}


def import_items(
    root: Path, name: str, source: str, notes: str,
    items: Iterable[tuple[str, str, bytes, dict]], *, purpose: str = "training", pairs: bytes | None = None,
) -> dict:
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise ValueError("This dataset already exists")
    with tempfile.TemporaryDirectory(dir=root.parent) as staging:
        temp = Path(staging) / "dataset"
        (temp / "raw").mkdir(parents=True)
        (temp / "aligned").mkdir()
        samples: list[dict] = []
        invalid = 0
        for identity, filename, raw, origin in items:
            try:
                image_bytes(raw)
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                invalid += 1
                continue
            identity_key = hashlib.sha256(identity.encode()).hexdigest()[:16]
            number = len(samples)
            target = Path("raw") / identity_key / f"{number:07}.img"
            (temp / target).parent.mkdir(exist_ok=True)
            (temp / target).write_bytes(seal(raw))
            samples.append({
                "id": number, "filename": filename, "identity": identity, "raw": target.as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(), "provenance": {"source": source, **origin},
            })
        if not samples:
            raise ValueError("No readable images found in identity folders")
        if pairs is not None:
            (temp / "pairs.txt").write_bytes(pairs)
        meta = {"id": root.name, "name": name, "source": source, "notes": notes, "purpose": purpose,
                "hash": dataset_digest(samples), "samples": samples, "rejected": {"invalid_image": invalid}}
        write_json(temp / "meta.json", meta)
        temp.replace(root)
        return meta


def difference_hash(image: Image.Image) -> int:
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits((gray[:, 1:] > gray[:, :-1]).reshape(-1))
    return int.from_bytes(bits.tobytes(), "big")


def split_samples(rows: list[dict], seed: int, val_fraction: float) -> dict:
    counts = Counter(row["identity"] for row in rows)
    eligible = sorted(identity for identity, count in counts.items() if count >= 2)
    if len(eligible) < 6:
        raise ValueError("Training needs at least 6 identities with 2 usable images each after preprocessing.")
    random.Random(seed).shuffle(eligible)
    val_size = min(len(eligible) - 4, max(2, round(len(eligible) * val_fraction)))
    test_size = min(len(eligible) - val_size - 2, max(2, round(len(eligible) * 0.15)))
    split = {"train": eligible[val_size + test_size:], "val": eligible[:val_size],
             "test": eligible[val_size:val_size + test_size]}
    verify_split(rows, split)
    return split


def verify_split(rows: list[dict], split: dict) -> None:
    owners: dict[str, str] = {}
    for part, identities in split.items():
        for identity in identities:
            if identity in owners:
                raise ValueError("Identity leakage across dataset splits")
            owners[identity] = part
    hashes: dict[str, str] = {}
    for row in rows:
        partition = owners.get(row["identity"])
        if partition is None:
            continue
        for key in (row["sha256"], row.get("similarity_group", row["sha256"])):
            previous = hashes.setdefault(key, partition)
            if previous != partition:
                raise ValueError("Duplicate images appear across dataset splits")


def preprocess(
    root: Path, *, mock: bool = False, seed: int = 42, val_fraction: float = 0.2,
    emit: Callable[[dict], None] = lambda _: None,
) -> dict:
    meta = metadata(root)
    if meta.get("mock_aligned", mock) != mock:
        raise ValueError("Create a separate dataset when switching between mock and real preprocessing.")
    detector = None if mock else get_detector()
    rejected = Counter(invalid_image=meta["rejected"].get("invalid_image", 0))
    digests: set[str] = set()
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    compact: list[int] = []
    rows = meta["samples"]
    protocol = meta["purpose"] == "lfw"
    for i, row in enumerate(rows, 1):
        aligned = (Path("aligned") / Path(row["raw"]).relative_to("raw")).as_posix()
        target = root / aligned
        row.pop("aligned", None)
        row.pop("rejected", None)
        aligned_data: bytes | None
        if target.exists():
            aligned_data = unseal(target.read_bytes())
        else:
            image = image_bytes(unseal((root / row["raw"]).read_bytes()))
            crop = image.resize((160, 160)) if detector is None else detector.detect(image)
            aligned_data = crop_bytes(crop) if crop is not None else None
        reason = None
        if aligned_data is None:
            reason = "no_face"
        elif not protocol:
            dhash = difference_hash(image_bytes(aligned_data))
            keys = [(band, (dhash >> (13 * band)) & 8191) for band in range(5)]
            neighbors = {index for key in keys for index in buckets[key]}
            if row["sha256"] in digests or any((dhash ^ compact[index]).bit_count() <= 4 for index in neighbors):
                reason = "duplicate_or_near_duplicate"
            else:
                for key in keys:
                    buckets[key].append(len(compact))
                compact.append(dhash)
                digests.add(row["sha256"])
        if reason:
            rejected[reason] += 1
            row["rejected"] = reason
        elif aligned_data is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    tmp.write(seal(aligned_data))
                Path(tmp.name).replace(target)
            row["aligned"] = aligned
            row["similarity_group"] = row["sha256"]
        if i % 25 == 0 or i == len(rows):
            emit({"progress": i / len(rows), "processed": i, "total": len(rows), "rejected": dict(rejected)})
    meta["rejected"] = dict(rejected)
    meta["preprocessed"] = True
    meta["mock_aligned"] = mock
    write_json(root / "meta.json", meta)
    aligned_rows = [row for row in rows if row.get("aligned")]
    if not protocol:
        try:
            write_json(root / "splits.json", split_samples(aligned_rows, seed, val_fraction))
        except ValueError as exc:
            (root / "splits.json").unlink(missing_ok=True)
            meta["split_error"] = str(exc)
            write_json(root / "meta.json", meta)
    return meta


def summary(root: Path) -> dict:
    meta = metadata(root)
    counts = Counter(row["identity"] for row in meta["samples"])
    split = root / "splits.json"
    return {
        **{key: value for key, value in meta.items() if key != "samples"},
        "identities": len(counts), "images": sum(counts.values()),
        "histogram": dict(sorted(Counter(counts.values()).items())),
        "aligned": sum(bool(row.get("aligned")) for row in meta["samples"]),
        "split": json.loads(split.read_text()) if split.exists() else None,
        "samples": [{"id": row["id"], "identity": row["identity"], "aligned": bool(row.get("aligned"))}
                    for row in meta["samples"][:24]],
    }


def delete_subject(root: Path, user_id: str) -> None:
    meta = metadata(root)
    samples = [row for row in meta["samples"] if row["provenance"].get("user_id") != user_id]
    if len(samples) == len(meta["samples"]):
        return
    if not samples:
        shutil.rmtree(root)
        return
    for row in meta["samples"]:
        if row["provenance"].get("user_id") == user_id:
            for key in ("raw", "aligned"):
                if row.get(key):
                    (root / row[key]).unlink(missing_ok=True)
    meta["samples"], meta["hash"] = samples, dataset_digest(samples)
    (root / "splits.json").unlink(missing_ok=True)
    write_json(root / "meta.json", meta)


def append_captures(root: Path, items: list[tuple[str, str, bytes, dict]]) -> None:
    meta = metadata(root)
    if meta["source"] != "webcam":
        raise ValueError("New webcam identities can be added to webcam datasets only.")
    number = max((row["id"] for row in meta["samples"]), default=-1) + 1
    for identity, filename, raw, origin in items:
        identity_key = hashlib.sha256(identity.encode()).hexdigest()[:16]
        location = f"raw/{identity_key}/{number:07}.img"
        target = root / location
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(seal(raw))
        meta["samples"].append({
            "id": number, "filename": filename, "identity": identity, "raw": location,
            "sha256": hashlib.sha256(raw).hexdigest(), "provenance": {"source": "webcam", **origin},
        })
        number += 1
    meta["hash"] = dataset_digest(meta["samples"])
    meta["preprocessed"] = False
    (root / "splits.json").unlink(missing_ok=True)
    write_json(root / "meta.json", meta)
