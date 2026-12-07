import torch
from torch import nn
from torch.nn import functional as F


class SmokeBackbone(nn.Module):
    """Tiny trainable backbone for exercising the full CPU checkpoint pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(193, 512, bias=False)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[:193, :].copy_(torch.eye(193))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        means = F.adaptive_avg_pool2d((values * 128 + 127.5) / 255, 8)
        pixels = means.permute(0, 2, 3, 1).flatten(1)
        return F.normalize(self.projection(torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1)))
