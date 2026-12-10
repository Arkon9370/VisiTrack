"""Run one durable job in an isolated subprocess."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import traceback
from pathlib import Path
from time import monotonic, sleep

from filelock import FileLock

from core.config import settings
from training.data import dataset_root, folder_items, import_items, preprocess, summary, write_json, zip_items
from training.train import RunConfig, run

from .db import SessionLocal
from .model_ops import evaluate, stage_promotion
from .models import FaceCrop, Job, User
from .queue import job_dir
from .runtime import unseal


class Cancelled(Exception):
    pass


def dispatch(job_id: str, attempt: str) -> int:
    directory = job_dir(job_id)
    result = directory / f"result-{attempt}.json"
    staged = directory / f"vectors-{attempt}.bin"
    succeeded = False

    def check() -> None:
        with SessionLocal() as db:
            row = db.get(Job, job_id)
            if row is None or row.attempt != attempt or row.status != "running":
                raise Cancelled

    def emit(event: dict) -> None:
        check()
        with SessionLocal.begin() as db:
            row = db.get(Job, job_id)
            if row is None or row.attempt != attempt or row.status != "running":
                raise Cancelled
            if "progress" in event:
                row.progress = max(0.0, min(1.0, float(event["progress"])))
        if event.get("event") == "epoch":
            validation = {k: v for k, v in event["validation"].items() if k not in {"thresholds", "far", "frr"}}
            event = {**event, "validation": validation}
        with (directory / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event, allow_nan=False) + "\n")
        if event.get("event"):
            label = f" {event['epoch']}" if "epoch" in event else ""
            print(f"{event['event']}{label}", flush=True)

    try:
        check()
        if settings.mock_ml:
            deadline = monotonic() + min(10, float(os.getenv("VISITRACK_TEST_JOB_DELAY", "0")))
            while monotonic() < deadline:
                check()
                sleep(0.08)
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if job is None:
                return 3
            params = job.params
            db.expunge(job)
        print(f"Starting {job.name}", flush=True)
        if job.kind == "train":
            config = {
                **params.get("config", {}), "output": directory / "run",
                "dataset": dataset_root(params["dataset"]) if params.get("dataset") else None,
                "resume": params.get("resume", False),
            }
            payload = run(RunConfig(**config), emit, check)
        elif job.kind == "preprocess":
            root = dataset_root(params["dataset"])
            preprocess(root, mock=settings.mock_ml, emit=emit)
            payload = summary(root)
        elif job.kind == "import":
            payload = import_dataset(job, directory, check)
        elif job.kind == "promote":
            with SessionLocal() as db:
                payload = stage_promotion(db, params["model"], staged,
                                          emit, params["override"])
        elif job.kind == "evaluate":
            with SessionLocal() as db:
                payload = evaluate(
                    db, dataset_root(params["dataset"]) if params.get("dataset") else None,
                    params["model"], params["strategy"], params["target"], params["far"], emit,
                )
        elif job.kind == "weights":
            from core.embedder import prepare_weights

            payload = prepare_weights(emit)
        else:
            raise ValueError(f"Unknown job kind: {job.kind}")
        check()
        write_json(result, payload)
        print("Job finished", flush=True)
        succeeded = True
        return 0
    except Cancelled:
        print("Job stopped", flush=True)
        return 3
    except Exception as exc:
        traceback.print_exc()
        write_json(result, {"error": str(exc)})
        return 1
    finally:
        if not succeeded:
            staged.unlink(missing_ok=True)
        for filename in ("incoming.zip", "incoming-pairs.txt"):
            (directory / filename).unlink(missing_ok=True)
        if (directory / "download").is_dir():
            shutil.rmtree(directory / "download")


def import_dataset(job: Job, directory: Path, check) -> dict:
    params = job.params
    source = params["source"]
    root = dataset_root(params["dataset"])
    pairs = None
    if source == "folder":
        items = folder_items(Path(params["folder"]))
        if params["purpose"] == "lfw":
            pairs = (directory / "incoming-pairs.txt").read_bytes()
    elif source == "zip":
        items = zip_items(directory / "incoming.zip")
        if params["purpose"] == "lfw":
            pairs = (directory / "incoming-pairs.txt").read_bytes()
    elif source == "enrolled":
        def enrolled():
            with SessionLocal() as db:
                query = db.query(FaceCrop, User).join(User).filter(
                    User.consent_at.is_not(None), User.training_opt_in.is_(True), User.is_active.is_(True),
                )
                for crop, person in query:
                    yield person.id, f"{crop.id}.png", unseal(crop.image), {
                        "user_id": person.id, "consent_at": person.consent_at.isoformat(),
                    }

        items = enrolled()
    elif source == "kaggle":
        slug = params["slug"]
        if not re.fullmatch(r"[\w-]+/[\w-]+", slug):
            raise ValueError("Enter the Kaggle dataset identifier in owner/dataset format")
        if not shutil.which("kaggle"):
            raise ValueError("Install the optional Kaggle CLI and configure credentials in the data directory")
        storage = directory / "download"
        storage.mkdir(exist_ok=True)
        env = {**os.environ, "KAGGLE_CONFIG_DIR": str(settings.data_dir / "kaggle")}
        with subprocess.Popen(["kaggle", "datasets", "download", "-d", slug, "-p", str(storage)], env=env) as process:
            try:
                while process.poll() is None:
                    check()
                    sleep(0.5)
            except Cancelled:
                process.terminate()
                raise
            if process.returncode:
                raise ValueError("Kaggle download failed. Verify your credentials, dataset and terms in Kaggle.")
        archives = list(storage.glob("*.zip"))
        if len(archives) != 1:
            raise ValueError("The Kaggle download did not return one dataset ZIP")
        items = zip_items(archives[0])
    else:
        raise ValueError("Unsupported dataset source")

    def monitored_items():
        for item in items:
            check()
            yield item

    import_items(root, job.name, source, params["notes"], monitored_items(), purpose=params["purpose"], pairs=pairs)
    return summary(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("attempt")
    args = parser.parse_args(argv)
    with FileLock(job_dir(args.id) / ".worker.lock", timeout=45):
        return dispatch(args.id, args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
