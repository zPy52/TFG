from __future__ import annotations

import math

import torch

from src.context._qwen import (
  create_qwen_bundle,
  finalize_attention_output,
  maybe_apply_rope,
  maybe_update_kv_cache,
  patch_attention_modules,
  project_qkv,
  repeat_kv,
)


def _dct_basis(seq_len: int, rank: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
  positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
  freqs = torch.arange(rank, device=device, dtype=torch.float32).unsqueeze(0)
  basis = torch.cos(math.pi * (positions + 0.5) * freqs / seq_len)
  basis[:, :1] = basis[:, :1] / math.sqrt(seq_len)
  if rank > 1:
    basis[:, 1:] = basis[:, 1:] * math.sqrt(2.0 / seq_len)
  return basis.to(dtype)


def create_dct_qwen(
  model_id: str = "Qwen/Qwen3-1.7B",
  enable_thinking: bool = False,
  projection_rank: int = 256,
  load_in_4bit: bool = True,
):
  bundle = create_qwen_bundle(
    variant_name="dct",
    model_id=model_id,
    tokenizer_id=model_id,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
    notes=[f"DCT-compressed causal attention with projection_rank={projection_rank}."],
  )

  def _build_forward(module):
    def _forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings=None,
      attention_mask=None,
      past_key_values=None,
      cache_position=None,
      **kwargs,
    ):
      del attention_mask
      del kwargs

      input_shape, query_states, key_states, value_states = project_qkv(self, hidden_states)
      query_states, key_states = maybe_apply_rope(query_states, key_states, position_embeddings)
      key_states, value_states = maybe_update_kv_cache(
        self,
        key_states,
        value_states,
        position_embeddings=position_embeddings,
        past_key_values=past_key_values,
        cache_position=cache_position,
      )

      key_states = repeat_kv(key_states, self.num_key_value_groups)
      value_states = repeat_kv(value_states, self.num_key_value_groups)

      seq_len = key_states.shape[2]
      rank = min(projection_rank, seq_len)
      basis = _dct_basis(seq_len, rank, query_states.device, query_states.dtype)

      compressed_key = torch.zeros(
        key_states.shape[0],
        key_states.shape[1],
        rank,
        key_states.shape[-1],
        device=key_states.device,
        dtype=key_states.dtype,
      )
      compressed_value = torch.zeros_like(compressed_key)
      outputs = []

      for token_idx in range(seq_len):
        coeff = basis[token_idx].view(1, 1, rank, 1)
        compressed_key = compressed_key + coeff * key_states[:, :, token_idx].unsqueeze(-2)
        compressed_value = compressed_value + coeff * value_states[:, :, token_idx].unsqueeze(-2)

        scores = torch.einsum(
          "bhd,bhrd->bhr",
          query_states[:, :, token_idx],
          compressed_key,
        )
        scores = scores * (self.scaling / math.sqrt(max(rank, 1)))
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
        output = torch.einsum("bhr,bhrd->bhd", weights, compressed_value)
        outputs.append(output)

      attn_output = torch.stack(outputs, dim=2)
      attn_output = finalize_attention_output(self, attn_output, input_shape)
      return attn_output, None

    return _forward

  patch_attention_modules(
    bundle.model,
    patch_name="dct",
    forward_builder=_build_forward,
  )
  return bundle
