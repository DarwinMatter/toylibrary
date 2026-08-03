import torch


def tensor_square(x: torch.Tensor) -> torch.Tensor:
    """Compute the elementwise square of a tensor."""
    return x**2


def tensor_sum(x: torch.Tensor) -> torch.Tensor:
    """Compute the sum of all tensor elements."""
    return torch.sum(x)
