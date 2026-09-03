"""
training/train.py
------------------
Fine-tuning entry point for the FaceNet backbone, supporting two loss
options selected via --loss:

    cross_entropy   (the original project's approach — label-smoothed CE
                      on a softmax classification head)
    arcface         (angular-margin metric learning — training/losses.py)

Identity-aware split
---------------------
`torchvision.datasets.ImageFolder` gives images grouped by identity
subfolder. A naive random split can put different images of the SAME
identity in both train and validation, which invalidates verification-style
evaluation (the model can "recognise" a validation image partly because it
saw a near-duplicate during training). `_identity_aware_split` instead
splits at the *identity* level: some identities are held out entirely,
so validation measures generalisation to faces not trained on and can be
combined with evaluation/calibration.py for verification metrics on the
held-out split.

This script is provided as complete, runnable code but has NOT been
executed against a real dataset in this environment (no GPU / dataset
available here). Do not trust any metric until you actually run it and
inspect evaluation/results/.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1, training
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from .losses import ArcFaceLoss

logger = logging.getLogger(__name__)

_TRAIN_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)

_EVAL_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def _identity_aware_split(dataset: datasets.ImageFolder, val_fraction: float, seed: int) -> tuple[Subset, Subset]:
    """Hold out whole identities for validation rather than random images."""
    identities = list(range(len(dataset.classes)))
    rng = random.Random(seed)
    rng.shuffle(identities)
    n_val_identities = max(1, int(len(identities) * val_fraction))
    val_identity_set = set(identities[:n_val_identities])

    train_idx, val_idx = [], []
    for i, (_, label) in enumerate(dataset.samples):
        (val_idx if label in val_identity_set else train_idx).append(i)

    logger.info(
        "Identity-aware split: %d/%d identities held out for validation (%d train samples, %d val samples)",
        n_val_identities,
        len(identities),
        len(train_idx),
        len(val_idx),
    )
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def fine_tune(
    data_dir: Path,
    output_path: Path,
    loss_type: str = "cross_entropy",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    val_fraction: float = 0.15,
    num_workers: int = 2,
    seed: int = 42,
    mixed_precision: bool = False,
) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Fine-tuning on %s with loss=%s", device, loss_type)

    full_dataset = datasets.ImageFolder(str(data_dir), transform=_TRAIN_TRANSFORMS)
    num_classes = len(full_dataset.classes)
    train_subset, val_subset = _identity_aware_split(full_dataset, val_fraction, seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=training.collate_fn,
        pin_memory=device.type == "cuda",
    )

    backbone = InceptionResnetV1(pretrained="vggface2", classify=False).to(device)

    if loss_type == "cross_entropy":
        head = nn.Linear(512, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        params = list(backbone.parameters()) + list(head.parameters())

        def compute_loss(imgs, labels):
            embeddings = backbone(imgs)
            logits = head(embeddings)
            return criterion(logits, labels)

    elif loss_type == "arcface":
        arcface = ArcFaceLoss(in_features=512, out_features=num_classes).to(device)
        params = list(backbone.parameters()) + list(arcface.parameters())

        def compute_loss(imgs, labels):
            embeddings = backbone(imgs)
            return arcface(embeddings, labels)

    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}. Use 'cross_entropy' or 'arcface'.")

    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision and device.type == "cuda")

    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        backbone.train()
        running_loss, total = 0.0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", unit="batch")
        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=mixed_precision and device.type == "cuda"):
                loss = compute_loss(imgs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * imgs.size(0)
            total += imgs.size(0)
            bar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / max(total, 1)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        logger.info("Epoch %d/%d — train_loss: %.4f", epoch, epochs, epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(backbone.state_dict(), output_path)
            logger.info("Checkpoint saved -> %s", output_path)

    logger.info("Fine-tuning complete. Best train loss: %.4f", best_loss)
    return {
        "history": history,
        "best_train_loss": best_loss,
        "num_classes": num_classes,
        "n_train_samples": len(train_subset),
        "n_val_samples": len(val_subset),
        "loss_type": loss_type,
        "val_identities_held_out": True,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune VisiTrack's FaceNet backbone.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/facenet_finetuned.pth"))
    parser.add_argument("--loss", choices=["cross_entropy", "arcface"], default="cross_entropy")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    args = _parse_args()
    fine_tune(
        data_dir=args.data_dir,
        output_path=args.output,
        loss_type=args.loss,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        seed=args.seed,
        mixed_precision=args.mixed_precision,
    )
