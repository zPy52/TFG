"""
Simplified fixed-step TRM for puzzle solving.

Main differences vs HRM in this repository:
  - TRM uses one shared recursive module (no separate H/L modules).
  - It iteratively refines a latent pair (z, y) over fixed recursion steps.
  - It keeps the same output contract as HRM trainer-friendly code:
      {"loss": ..., "logits": ..., "z": (...)}.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import TRMBlock
from .rms_norm import RMSNorm


class TRM(nn.Module):
  def __init__(
    self,
    *,
    vocab_size: int,
    seq_len: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    dropout: float = 0.1,
    H_cycles: int = 3,
    L_cycles: int = 6,
    L_layers: int = 2,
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
      "H_cycles": H_cycles,
      "L_cycles": L_cycles,
      "L_layers": L_layers,
      **kwargs,
    }
    self.H_cycles = H_cycles
    self.L_cycles = L_cycles
    self.L_layers = L_layers

    self.token_embeddings = nn.Embedding(vocab_size, d_model)
    self.pos_embeddings = nn.Embedding(seq_len, d_model)
    self.register_buffer("pos_ids", torch.arange(seq_len).unsqueeze(0))

    self.recursive_blocks = nn.ModuleList(
      [TRMBlock(d_model, n_heads, d_ff, dropout) for _ in range(L_layers)]
    )
    self.state_norm = RMSNorm(d_model)
    self.output_norm = RMSNorm(d_model)
    self.output_head = nn.Linear(d_model, vocab_size, bias=False)

  def _step(
    self,
    z: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    # Refine latent state z from previous state, current answer estimate y and input x.
    h = self.state_norm(z + y + x)
    for block in self.recursive_blocks:
      h = block(h, key_padding_mask=key_padding_mask)
    z_new = h
    y_new = y + z_new
    return z_new, y_new

  def forward(
    self,
    input_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    z: tuple[torch.Tensor, torch.Tensor] | None = None,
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
      z_state = torch.zeros(batch_size, seq_len, d_model, device=device)
      y_state = torch.zeros_like(z_state)
    else:
      z_state, y_state = z

    total_steps = self.H_cycles * self.L_cycles

    with torch.no_grad():
      for _ in range(max(0, total_steps - 1)):
        z_state, y_state = self._step(
          z_state, y_state, x, key_padding_mask=key_padding_mask
        )

    z_state, y_state = self._step(
      z_state, y_state, x, key_padding_mask=key_padding_mask
    )

    logits = self.output_head(self.output_norm(y_state))
    loss = None
    if labels is not None:
      loss = F.cross_entropy(
        logits.view(-1, self.config["vocab_size"]),
        labels.view(-1),
        ignore_index=-100,
      )

    return {"loss": loss, "logits": logits, "z": (z_state, y_state)}

  def predict(
    self,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    with torch.inference_mode():
      out = self.forward(input_ids, attention_mask=attention_mask)
    return out["logits"].argmax(dim=-1)
