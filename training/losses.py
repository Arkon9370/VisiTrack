"""
training/losses.py
-------------------
ArcFace (Additive Angular Margin) loss head, as described in
Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face
Recognition" (CVPR 2019). This is a standard, textbook implementation used
during *training only* (it replaces the final classification layer);
inference still just runs the backbone up to the 512-D embedding.

This module has NOT been exercised on a real dataset in this repo — no
GPU/dataset was available in this environment. It is provided as a real,
importable, unit-testable (via shape checks) building block for
`training/train.py`, so a training run with `--loss arcface` is a config
flag away rather than something to build from scratch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcMarginProduct(nn.Module):
    """
    Computes ArcFace logits: cos(theta + m) for the ground-truth class,
    cos(theta) for all others, scaled by `s`.

    Parameters
    ----------
    in_features : int
        Embedding dimensionality (512 for InceptionResnetV1).
    out_features : int
        Number of training identities (classes).
    s : float
        Feature re-scale factor (norm of the embedding after normalisation).
        64.0 is the value used in the original paper.
    m : float
        Additive angular margin, in radians. 0.5 is the paper's default.
    """

    def __init__(self, in_features: int, out_features: int, s: float = 64.0, m: float = 0.5) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        # Threshold beyond which adding the margin would push cos(theta+m)
        # past the monotonic region of cosine -- handled with the standard
        # "easy margin" fallback described in the reference implementation.
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        sine = torch.sqrt(torch.clamp(1.0 - cosine.pow(2), min=0.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


class ArcFaceLoss(nn.Module):
    """Wraps ArcMarginProduct + cross-entropy into a single training loss."""

    def __init__(self, in_features: int, out_features: int, s: float = 64.0, m: float = 0.5) -> None:
        super().__init__()
        self.margin = ArcMarginProduct(in_features, out_features, s=s, m=m)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self.margin(embeddings, labels)
        return self.criterion(logits, labels)
