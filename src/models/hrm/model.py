"""
Simplified fixed-step HRM for puzzle solving.

Inspired by Wang et al., "Hierarchical Reasoning Model" (arXiv:2506.21734):
  - Two recurrent modules (H and L) with different update frequencies.
  - One-step gradient approximation: N*T-1 updates under no_grad, last update with grad.
  - Trainer-friendly return contract: {"loss": ..., "logits": ..., "z": (...)}.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .block import HRMBlock
from .rms_norm import RMSNorm


class HRM(nn.Module):
  def __init__(
    self,
    *,
    vocab_size: int,
    seq_len: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    dropout: float = 0.1,
    N: int = 2,
    T: int = 2,
    **kwargs,
  ):
    super().__init__()
    self.config = {
      "vocab_size": vocab_size,
      "seq_len": seq_len,
      "d_model": d_model,
      "n_heads": n_heads,
      "d_ff": d_ff,
      "dropout": dropout,
      "N": N,
      "T": T,
      **kwargs,
    }
    self.N = N
    self.T = T

    self.token_embeddings = nn.Embedding(vocab_size, d_model)
    self.pos_embeddings = nn.Embedding(seq_len, d_model)
    self.register_buffer("pos_ids", torch.arange(seq_len).unsqueeze(0))

    self.L_module = HRMBlock(d_model, n_heads, d_ff, dropout)
    self.H_module = HRMBlock(d_model, n_heads, d_ff, dropout)
    self.state_norm_L = RMSNorm(d_model)
    self.state_norm_H = RMSNorm(d_model)

    self.output_norm = RMSNorm(d_model)
    self.output_head = nn.Linear(d_model, vocab_size, bias=False)

  def _step(
    self,
    z_H: torch.Tensor,
    z_L: torch.Tensor,
    x: torch.Tensor,
    *,
    do_h_update: bool,
    key_padding_mask: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    z_L_new = self.L_module(
      self.state_norm_L(z_L + z_H + x),
      key_padding_mask=key_padding_mask,
    )
    if do_h_update:
      z_H_new = self.H_module(
        self.state_norm_H(z_H + z_L_new),
        key_padding_mask=key_padding_mask,
      )
    else:
      z_H_new = z_H
    return z_H_new, z_L_new

  def forward(
    self,
    input_ids: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    z: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
  ) -> dict:
    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    d_model = self.config["d_model"]

    x = self.token_embeddings(input_ids) + self.pos_embeddings(
      self.pos_ids[:, :seq_len]
    )
    key_padding_mask = (
      (attention_mask == 0) if attention_mask is not None else None
    )

    if z is None:
      z_H = torch.zeros(batch_size, seq_len, d_model, device=device)
      z_L = torch.zeros_like(z_H)
    else:
      z_H, z_L = z

    total_steps = self.N * self.T

    with torch.no_grad():
      for i in range(max(0, total_steps - 1)):
        do_h_update = ((i + 1) % self.T == 0)
        z_H, z_L = self._step(
          z_H, z_L, x,
          do_h_update=do_h_update,
          key_padding_mask=key_padding_mask,
        )

    do_h_update = (total_steps % self.T == 0)
    z_H, z_L = self._step(
      z_H, z_L, x,
      do_h_update=do_h_update,
      key_padding_mask=key_padding_mask,
    )

    logits = self.output_head(self.output_norm(z_H))
    loss = None
    if labels is not None:
      loss = F.cross_entropy(
        logits.view(-1, self.config["vocab_size"]),
        labels.view(-1),
        ignore_index=-100,
      )

    return {"loss": loss, "logits": logits, "z": (z_H, z_L)}

  def predict(
    self,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    with torch.inference_mode():
      out = self.forward(input_ids, attention_mask=attention_mask)
    return out["logits"].argmax(dim=-1)
