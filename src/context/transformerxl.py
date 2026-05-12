from __future__ import annotations

from types import MethodType

import torch

from src.context._qwen import (
  ContextModelBundle,
  create_qwen_bundle,
  finalize_attention_output,
  load_causal_lm,
  load_tokenizer,
  maybe_apply_rope,
  maybe_update_kv_cache,
  patch_attention_modules,
  project_qkv,
  repeat_kv,
)


def create_transformer_xl_qwen(
  model_id: str = "Qwen/Qwen3-1.7B",
  enable_thinking: bool = False,
  mem_len: int = 1024,
  load_in_4bit: bool = True,
):
  bundle = create_qwen_bundle(
    variant_name="transformer_xl",
    model_id=model_id,
    tokenizer_id=model_id,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
    notes=[f"Transformer-XL style memory enabled with mem_len={mem_len}."],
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

      memory_key = getattr(self, "_txl_memory_key", None)
      memory_value = getattr(self, "_txl_memory_value", None)
      if memory_key is not None and memory_value is not None:
        key_states = torch.cat([memory_key.to(key_states.dtype), key_states], dim=2)
        value_states = torch.cat([memory_value.to(value_states.dtype), value_states], dim=2)

      expanded_mask = attention_mask
      if attention_mask is not None and memory_key is not None:
        mem_tokens = memory_key.shape[2]
        zero_prefix = torch.zeros(
          attention_mask.shape[0],
          attention_mask.shape[1],
          attention_mask.shape[2],
          mem_tokens,
          device=attention_mask.device,
          dtype=attention_mask.dtype,
        )
        expanded_mask = torch.cat([zero_prefix, attention_mask], dim=-1)

      attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
      if expanded_mask is not None:
        attn_weights = attn_weights + expanded_mask[:, :, :, : key_states.shape[-2]]
      attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
      attn_output = torch.matmul(attn_weights, value_states)
      current_memory_key = key_states[:, :, -mem_len:, :].detach()
      current_memory_value = value_states[:, :, -mem_len:, :].detach()
      self._txl_memory_key = current_memory_key
      self._txl_memory_value = current_memory_value

      attn_output = finalize_attention_output(self, attn_output, input_shape)
      return attn_output, attn_weights

    return _forward

  patch_attention_modules(
    bundle.model,
    patch_name="transformer_xl",
    forward_builder=_build_forward,
  )

  def _reset_context_memory(self) -> None:
    for module in self.modules():
      if hasattr(module, "_txl_memory_key"):
        module._txl_memory_key = None
      if hasattr(module, "_txl_memory_value"):
        module._txl_memory_value = None

  bundle.model.reset_context_memory = MethodType(_reset_context_memory, bundle.model)
  return bundle


def create_transformer_xl_fallback(
  model_id: str = "transfo-xl/transfo-xl-wt103",
):
  model = load_causal_lm(
    model_id,
    load_in_4bit=False,
  )
  tokenizer = load_tokenizer(model_id)
  return ContextModelBundle(
    model=model,
    tokenizer=tokenizer,
    variant_name="transformer_xl",
    model_id=model_id,
    tokenizer_id=model_id,
    thinking_enabled=False,
    uses_shared_tokenizer=False,
    notes=["Fallback Transformer-XL baseline with its native tokenizer."],
  )
