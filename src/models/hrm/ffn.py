import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
  """SwiGLU feed-forward network: W3(SiLU(W1(x)) * W2(x))."""

  def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
    super().__init__()
    self.w1 = nn.Linear(d_model, d_ff, bias=False)
    self.w2 = nn.Linear(d_model, d_ff, bias=False)
    self.w3 = nn.Linear(d_ff, d_model, bias=False)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))
