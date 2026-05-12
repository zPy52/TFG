import torch
import torch.nn as nn

from src.models.hrm.ffn import SwiGLUFFN
from src.models.hrm.rms_norm import RMSNorm


class TRMBlock(nn.Module):
  """
  Shared recursive block used at every TRM recursion step.

  Structure: RMSNorm -> bidirectional self-attention -> RMSNorm -> SwiGLU FFN.
  """

  def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
    super().__init__()
    self.norm1 = RMSNorm(d_model)
    self.norm2 = RMSNorm(d_model)
    self.attn = nn.MultiheadAttention(
      d_model, n_heads, dropout=dropout, batch_first=True
    )
    self.mlp = SwiGLUFFN(d_model, d_ff, dropout)
    self.dropout = nn.Dropout(dropout)

  def forward(
    self,
    x: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    x_norm = self.norm1(x)
    attn_out, _ = self.attn(
      x_norm, x_norm, x_norm,
      key_padding_mask=key_padding_mask,
      need_weights=False,
    )
    x = x + self.dropout(attn_out)
    x = x + self.dropout(self.mlp(self.norm2(x)))
    return x
