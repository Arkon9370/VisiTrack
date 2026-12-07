"""Fine-tune and evaluate an embedding model on identity-disjoint data."""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import platform
import random
import subprocess
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from backend.runtime import unseal
from core.config import settings
from core.device import device_name
from evaluation.protocols import baseline_wins, issue_metrics

from .data import import_items, metadata, preprocess, split_samples, write_json


class RunConfig(BaseModel):
    dataset: Path | None = None
    output: Path = Field(default_factory=lambda: settings.data_dir / "runs" / "local")
    smoke: bool = False
    epochs: int = Field(default=8, ge=1, le=500)
    batch_size: int = Field(default=8, ge=2, le=256)
    lr: float = Field(default=0.0003, gt=0, le=0.1)
    loss: str = Field(default="arcface", pattern="^(ce|arcface)$")
    margin: float = Field(default=0.35, ge=0, le=1)
    scale: float = Field(default=32, gt=0, le=128)
    head_epochs: int = Field(default=1, ge=0, le=100)
    late_epochs: int = Field(default=2, ge=0, le=100)
    warmup_epochs: int = Field(default=1, ge=0, le=100)
    patience: int = Field(default=4, ge=1, le=100)
    val_fraction: float = Field(default=0.2, ge=0.1, le=0.5)
    distillation: float = Field(default=0.25, ge=0, le=10)
    augmentation: bool = True
    mixed_precision: bool = False
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    images_per_identity: int = Field(default=20, ge=2, le=100)
    resume: bool = False

    @model_validator(mode="after")
    def check_dataset(self) -> RunConfig:
        if not self.smoke and self.dataset is None:
            raise ValueError("Select a preprocessed training dataset")
        return self


def synthetic_items():
    rng = np.random.default_rng(9)
    for identity in range(8):
        for number in range(5):
            pattern = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
            pattern[:, :, identity % 3] = np.clip(
                pattern[:, :, identity % 3].astype(int) // 2 + identity * 16, 0, 255,
            )
            buffer = io.BytesIO()
            Image.fromarray(pattern).resize((160, 160)).save(buffer, format="PNG")
            yield str(identity), f"{number}.png", buffer.getvalue(), {"generated": True}


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _save(torch, data, filename: Path) -> None:
    partial = filename.with_suffix(".tmp")
    torch.save(data, partial)
    os.replace(partial, filename)


def _cap(rows: list[dict], identities: list[str], cap: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["identity"]].append(row)
    return [row for identity in identities for row in groups[identity][:cap]]


def run(
    config: RunConfig, emit: Callable[[dict], None] = lambda _: None, check: Callable[[], None] = lambda: None,
) -> dict:
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install the ML requirements before starting training") from exc

    from .losses import ArcMarginProduct
    from .network import SmokeBackbone

    output = config.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "resume.pth"
    if checkpoint.exists() and not config.resume:
        raise ValueError("This run directory already has a checkpoint. Resume it or select another output directory.")
    root = config.dataset
    if config.smoke:
        torch.set_num_threads(1)
        root = output / "synthetic"
        if not root.exists():
            import_items(root, "Generated smoke dataset", "synthetic", "", synthetic_items())
            preprocess(root, mock=True)
    if root is None:
        raise ValueError("Select a preprocessed dataset")
    meta = metadata(root)
    if meta["purpose"] != "training" or not meta.get("preprocessed"):
        raise ValueError("Choose a preprocessed training dataset. LFW is evaluation-only.")
    if meta.get("mock_aligned") and not config.smoke:
        raise ValueError("Mock crops are reserved for synthetic runs.")
    rows = [row for row in meta["samples"] if row.get("aligned")]
    split = split_samples(rows, config.seed, config.val_fraction)
    train_rows = _cap(rows, split["train"], config.images_per_identity)
    val_rows = _cap(rows, split["val"], min(30, config.images_per_identity))
    test_rows = _cap(rows, split["test"], min(30, config.images_per_identity))
    class_index = {label: i for i, label in enumerate(split["train"])}
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = "cpu" if config.smoke else device_name(torch)
    if device == "cpu" and not config.smoke:
        torch.set_num_threads(settings.cpu_threads)
    use_bf16 = config.mixed_precision and device == "cuda" and torch.cuda.is_bf16_supported()

    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: (x * 255 - 127.5) / 128)])
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.18, contrast=0.15),
        eval_transform,
    ]) if config.augmentation else eval_transform

    class Images(Dataset):
        def __init__(self, samples: list[dict], transform) -> None:
            self.samples, self.transform = samples, transform

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int):
            row = self.samples[index]
            with Image.open(io.BytesIO(unseal((root / row["aligned"]).read_bytes()))) as image:
                return self.transform(image.convert("RGB")), class_index.get(row["identity"], -1)

    if config.smoke:
        model = SmokeBackbone()
    else:
        from core.embedder import FaceEmbedder

        model = FaceEmbedder().model
    model.to(device)
    baseline = copy.deepcopy(model).eval().requires_grad_(False)
    head = (
        ArcMarginProduct(512, len(class_index), s=config.scale, m=config.margin)
        if config.loss == "arcface" else nn.Linear(512, len(class_index))
    ).to(device)
    late_prefix = ("block8", "repeat_3", "last_linear", "last_bn", "projection")
    late: list[nn.Parameter] = []
    early: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        (late if name.startswith(late_prefix) else early).append(param)
    optimizer = torch.optim.AdamW([
        {"params": head.parameters(), "lr": config.lr},
        {"params": late, "lr": config.lr / 5},
        {"params": early, "lr": config.lr / 20},
    ])
    total_epochs = config.epochs

    def schedule(epoch: int) -> float:
        if epoch < config.warmup_epochs:
            return (epoch + 1) / max(1, config.warmup_epochs)
        return max(0.1, 1 - (epoch - config.warmup_epochs) / max(1, total_epochs - config.warmup_epochs))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    def metrics(network, samples: list[dict], protocol: str) -> dict:
        loader = DataLoader(Images(samples, eval_transform), batch_size=config.batch_size)
        vectors = []
        network.eval()
        with torch.inference_mode():
            for images, _labels in loader:
                check()
                vectors.extend(network(images.to(device)).cpu().numpy())
        return issue_metrics([row["identity"] for row in samples], vectors, protocol)

    training_config = config.model_dump(mode="json", exclude={"resume", "epochs"})
    original = output / "run_config.json"
    start, stale, best_eer, best_auc = 0, 0, float("inf"), -1.0
    if config.resume:
        if not checkpoint.exists() or not original.exists():
            raise ValueError("No complete training checkpoint exists to resume")
        stored = json.loads(original.read_text())
        if stored["config"] != training_config or stored["dataset_hash"] != meta["hash"] or stored["split"] != split:
            raise ValueError("Resume requires the original dataset, split and training configuration.")
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, stale, best_eer, best_auc = saved["epoch"], saved["stale"], saved["eer"], saved["auc"]
    else:
        write_json(original, {"config": training_config, "dataset_hash": meta["hash"], "split": split,
                              "git_commit": _git_revision(), "device": device, "torch": str(torch.__version__),
                              "python": platform.python_version(), "platform": platform.platform(),
                              "mixed_precision_used": use_bf16})
    val_baseline = metrics(baseline, val_rows, "validation identities")
    test_baseline = metrics(baseline, test_rows, "test identities")
    emit({"event": "baseline", "validation": val_baseline, "test": test_baseline})

    for epoch in range(start, config.epochs):
        since = perf_counter()
        torch.manual_seed(config.seed + epoch)
        for parameter in late:
            parameter.requires_grad_(epoch >= config.head_epochs)
        for parameter in early:
            parameter.requires_grad_(epoch >= config.head_epochs + config.late_epochs)
        model.train(epoch >= config.head_epochs)
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        head.train()
        loader = DataLoader(Images(train_rows, train_transform), batch_size=config.batch_size, shuffle=True)
        total_loss, correct, seen = 0.0, 0, 0
        for images, target in loader:
            check()
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                embedding = model(images)
                logits = head(embedding, target) if config.loss == "arcface" else head(embedding)
                loss = F.cross_entropy(logits, target)
                if config.distillation and epoch >= config.head_epochs:
                    with torch.no_grad():
                        teacher = baseline(images)
                    loss = loss + config.distillation * (1 - F.cosine_similarity(embedding, teacher)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 5)
            optimizer.step()
            total_loss += loss.item() * len(target)
            correct += int((logits.argmax(1) == target).sum())
            seen += len(target)
        validation = metrics(model, val_rows, "validation identities")
        candidate = (validation["eer"], -validation["roc_auc"])
        if candidate < (best_eer, -best_auc):
            best_eer, best_auc, stale = validation["eer"], validation["roc_auc"], 0
            _save(torch, model.state_dict(), output / "best.pth")
        else:
            stale += 1
        elapsed = perf_counter() - since
        record = {
            "event": "epoch", "epoch": epoch + 1, "progress": (epoch + 1) / config.epochs,
            "loss": total_loss / seen, "accuracy": correct / seen, "lr": optimizer.param_groups[0]["lr"],
            "images_per_second": seen / elapsed, "eta_seconds": elapsed * (config.epochs - epoch - 1),
            "validation": validation, "baseline_eer": val_baseline["eer"],
        }
        scheduler.step()
        _save(torch, {"epoch": epoch + 1, "model": model.state_dict(), "head": head.state_dict(),
                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "eer": best_eer, "auc": best_auc, "stale": stale}, checkpoint)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        emit(record)
        if stale >= config.patience:
            break
    model.load_state_dict(torch.load(output / "best.pth", map_location=device, weights_only=True))
    test = metrics(model, test_rows, "test identities")
    result = {"test": test, "baseline": test_baseline, "validation_baseline": val_baseline,
              "eer_delta": test["eer"] - test_baseline["eer"],
              "beats_baseline": baseline_wins(test, test_baseline), "synthetic": config.smoke,
              "dataset_hash": meta["hash"], "git_commit": json.loads(original.read_text())["git_commit"],
              "checkpoint": str(output / "best.pth")}
    write_json(output / "result.json", result)
    emit({"event": "result", "progress": 1, **result})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.config is None and not args.smoke:
        parser.error("Supply --config run.yaml or --smoke")
    payload = yaml.safe_load(args.config.read_text()) if args.config else {"epochs": 1, "head_epochs": 0}
    if args.smoke:
        payload["smoke"] = True
    if args.resume:
        payload["resume"] = True
    if args.output:
        payload["output"] = args.output
    run(RunConfig(**payload), lambda metric: print(json.dumps(metric, allow_nan=False), flush=True))


if __name__ == "__main__":
    main()
