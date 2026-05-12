import torch
import torch.nn as nn

class RMSNorm(nn.Module):
  """Root Mean Square Layer Normalization (no bias, learnable scale)."""

  def __init__(self, d_model: int, eps: float = 1e-8):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(d_model))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    rms = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
    return self.weight * (x * rms)

