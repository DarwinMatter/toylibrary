import torch
from torch import nn


class MultiplyBy(nn.Module):
    """Multiply a PyTorch tensor by a fixed value."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value * x
