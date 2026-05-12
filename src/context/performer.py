from __future__ import annotations

from src.context._qwen import (
  create_qwen_bundle,
  finalize_attention_output,
  maybe_apply_rope,
  maybe_update_kv_cache,
  patch_attention_modules,
  project_qkv,
  repeat_kv,
)

import torch


def _feature_projection(module, feature_dim: int, redraw_interval: int, device: torch.device) -> torch.Tensor:
  current_calls = getattr(module, "_performer_forward_calls", 0)
  projection = getattr(module, "_performer_projection", None)
  needs_refresh = (
    projection is None
    or projection.shape != (module.head_dim, feature_dim)
    or (redraw_interval > 0 and current_calls > 0 and current_calls % redraw_interval == 0)
  )
  if needs_refresh:
    new_projection = torch.randn(
      module.head_dim,
      feature_dim,
      device=device,
      dtype=torch.float32,
    )
    new_projection = torch.nn.functional.normalize(new_projection, dim=0)
    if projection is None:
      module.register_buffer("_performer_projection", new_projection, persistent=False)
    elif projection.shape != new_projection.shape:
      module._buffers["_performer_projection"] = new_projection
    else:
      projection.copy_(new_projection)
  module._performer_forward_calls = current_calls + 1
  return module._performer_projection


def _positive_feature_map(x: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
  projected = torch.einsum("bhtd,dm->bhtm", x.float(), projection.float())
  return torch.nn.functional.elu(projected) + 1.0 + 1e-4


def create_performer_qwen(
  model_id: str = "Qwen/Qwen3-1.7B",
  enable_thinking: bool = False,
  feature_dim: int = 256,
  redraw_interval: int = 1000,
  load_in_4bit: bool = True,
):
  bundle = create_qwen_bundle(
    variant_name="performer",
    model_id=model_id,
    tokenizer_id=model_id,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
    notes=[
      f"Performer-style causal attention with feature_dim={feature_dim}.",
      f"Projection redraw interval={redraw_interval}.",
    ],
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

      projection = _feature_projection(self, feature_dim, redraw_interval, query_states.device)
      query_features = _positive_feature_map(query_states, projection)
      key_features = _positive_feature_map(key_states, projection)

      key_value_prefix = torch.cumsum(
        torch.einsum("bhtm,bhtd->bhtmd", key_features, value_states.float()),
        dim=2,
      )
      key_prefix = torch.cumsum(key_features, dim=2)

      numerator = torch.einsum("bhtm,bhtmd->bhtd", query_features, key_value_prefix)
      denominator = torch.einsum("bhtm,bhtm->bht", query_features, key_prefix)
      denominator = denominator.unsqueeze(-1).clamp_min(1e-6)
      attn_output = (numerator / denominator).to(value_states.dtype)

      attn_output = finalize_attention_output(self, attn_output, input_shape)
      return attn_output, None

    return _forward

  patch_attention_modules(
    bundle.model,
    patch_name="performer",
    forward_builder=_build_forward,
  )
  return bundle
