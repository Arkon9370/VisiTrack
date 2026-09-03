"""
visitrack/core/trainer.py
--------------------------
Optional fine-tuning of the FaceNet backbone on a custom dataset.

Usage (CLI)
-----------
    python -m visitrack.core.trainer \\
        --data_dir  /path/to/dataset \\
        --output    data/facenet_finetuned.pth \\
        --epochs    5 \\
        --lr        1e-4

Dataset format expected
-----------------------
    data_dir/
        Alice/
            img1.jpg
            img2.jpg
        Bob/
            img1.jpg
        ...

This is the standard ``torchvision.datasets.ImageFolder`` layout.
The script is deliberately kept separate from the main app so fine-tuning
can be run independently (e.g. on Kaggle / Colab with a GPU).

Recommended datasets
--------------------
* VGGFace2   – https://www.kaggle.com/datasets/hearstmobilesolutions/vggface
* LFW        – https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
* Indian faces – https://www.kaggle.com/datasets/aryankashyapnaveen/indian-face-dataset
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1, training
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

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


def fine_tune(
    data_dir: Path,
    output_path: Path,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    num_workers: int = 2,
) -> None:
    """
    Fine-tune the InceptionResnetV1 backbone.

    Parameters
    ----------
    data_dir : Path
        Root directory of the training dataset in ImageFolder layout.
    output_path : Path
        Where to save the fine-tuned state-dict (.pth).
    epochs : int
        Number of full passes over the training data.
    batch_size : int
        Mini-batch size.
    lr : float
        Learning rate for Adam.
    num_workers : int
        DataLoader worker processes.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Fine-tuning on %s", device)

    dataset = datasets.ImageFolder(str(data_dir), transform=_TRAIN_TRANSFORMS)
    num_classes = len(dataset.classes)
    logger.info("Dataset: %d classes, %d samples", num_classes, len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=training.collate_fn,
        pin_memory=device.type == "cuda",
    )

    # Load model with a classification head for CE training
    model = InceptionResnetV1(
        pretrained="vggface2",
        classify=True,
        num_classes=num_classes,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        bar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", unit="batch")
        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)

            bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / total:.2%}",
            )

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        scheduler.step()

        logger.info(
            "Epoch %d/%d — loss: %.4f  acc: %.2f%%",
            epoch,
            epochs,
            epoch_loss,
            epoch_acc * 100,
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Save only the embedding trunk weights (no classifier head)
            trunk = InceptionResnetV1(pretrained="vggface2").to(device)
            trunk.load_state_dict(model.state_dict(), strict=False)
            torch.save(trunk.state_dict(), output_path)
            logger.info("Checkpoint saved → %s", output_path)

    logger.info("Fine-tuning complete. Best loss: %.4f", best_loss)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune VisiTrack FaceNet on a custom face dataset."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Root directory of the training dataset (ImageFolder layout).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/facenet_finetuned.pth"),
        help="Output path for the fine-tuned weights.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """
    Entry point for the `visitrack-train` console script (see setup.py).
    Same bug as `app:main` — setup.py declared `core.trainer:main` but this
    function did not exist, so `pip install -e .` produced a broken script.

    NOTE: this is the *original* cross-entropy-only trainer, kept for
    backward compatibility. Prefer `python -m training.train --loss arcface`
    (training/train.py) for the newer trainer with identity-aware
    validation splitting and an ArcFace option.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    fine_tune(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
