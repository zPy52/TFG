from __future__ import annotations

from dataclasses import dataclass

from src.context._qwen import load_tokenizer
from src.context.dct import create_dct_qwen
from src.context.performer import create_performer_qwen
from src.context.sliding_window import create_sliding_window_qwen
from src.context.transformerxl import (
  create_transformer_xl_fallback,
  create_transformer_xl_qwen,
)
from src.context.vanilla import create_vanilla_qwen


BASE_MODEL_ID = "Qwen/Qwen3-1.7B"
BASE_TOKENIZER_ID = "Qwen/Qwen3-1.7B"
FALLBACK_TRANSFORMER_XL_MODEL_ID = "transfo-xl/transfo-xl-wt103"
QWEN3_THINKING_MODES = ("disabled", "enabled")


@dataclass(slots=True)
class ContextVariantSpec:
  name: str
  base_model_id: str
  tokenizer_id: str
  thinking_enabled: bool
  max_train_length: int
  max_eval_lengths: tuple[int, ...]
  supports_unsloth: bool
  uses_shared_tokenizer: bool
  impl: str
  fallback_model_id: str | None = None


_VARIANT_TEMPLATES = {
  "vanilla": {
    "impl": "native dense causal attention",
    "supports_unsloth": True,
    "uses_shared_tokenizer": True,
  },
  "sliding_window": {
    "impl": "replace decoder attention with local causal window attention",
    "supports_unsloth": False,
    "uses_shared_tokenizer": True,
  },
  "performer": {
    "impl": "replace decoder attention with FAVOR+-style linear attention",
    "supports_unsloth": False,
    "uses_shared_tokenizer": True,
  },
  "transformer_xl": {
    "impl": "segment memory on top of Qwen decoder blocks",
    "supports_unsloth": False,
    "uses_shared_tokenizer": True,
    "fallback_model_id": FALLBACK_TRANSFORMER_XL_MODEL_ID,
  },
  "dct": {
    "impl": "DCT-compressed attention over causal prefixes",
    "supports_unsloth": False,
    "uses_shared_tokenizer": True,
  },
}


def _build_spec(name: str, thinking_enabled: bool) -> ContextVariantSpec:
  if name not in _VARIANT_TEMPLATES:
    raise KeyError(f"Unknown context variant: {name}")
  template = _VARIANT_TEMPLATES[name]
  return ContextVariantSpec(
    name=name,
    base_model_id=BASE_MODEL_ID,
    tokenizer_id=BASE_TOKENIZER_ID,
    thinking_enabled=thinking_enabled,
    max_train_length=4096,
    max_eval_lengths=(4096, 8192, 16384),
    supports_unsloth=template["supports_unsloth"],
    uses_shared_tokenizer=template["uses_shared_tokenizer"],
    impl=template["impl"],
    fallback_model_id=template.get("fallback_model_id"),
  )


def get_context_variant(name: str) -> ContextVariantSpec:
  if ":" in name:
    variant_name, thinking_mode = name.split(":", maxsplit=1)
    return resolve_context_variant(variant_name, thinking_mode)
  return _build_spec(name, thinking_enabled=False)


def resolve_context_variant(name: str, thinking_mode: str) -> ContextVariantSpec:
  normalized_mode = thinking_mode.strip().lower()
  if normalized_mode not in QWEN3_THINKING_MODES:
    raise ValueError(
      f"Unknown thinking mode: {thinking_mode}. Expected one of {QWEN3_THINKING_MODES}."
    )
  return _build_spec(name, thinking_enabled=normalized_mode == "enabled")


def list_context_variants() -> list[ContextVariantSpec]:
  return [
    _build_spec(name, thinking_enabled=(mode == "enabled"))
    for name in _VARIANT_TEMPLATES
    for mode in QWEN3_THINKING_MODES
  ]


def build_context_model(
  spec: ContextVariantSpec,
  *,
  model_id: str | None = None,
  tokenizer_id: str | None = None,
  load_in_4bit: bool = True,
  use_fallback_model: bool = False,
  window_size: int = 512,
  feature_dim: int = 256,
  redraw_interval: int = 1000,
  mem_len: int = 1024,
  projection_rank: int = 256,
):
  resolved_model_id = model_id or spec.base_model_id
  resolved_tokenizer_id = tokenizer_id or spec.tokenizer_id

  match spec.name:
    case "vanilla":
      bundle = create_vanilla_qwen(
        model_id=resolved_model_id,
        enable_thinking=spec.thinking_enabled,
        load_in_4bit=load_in_4bit,
      )
    case "sliding_window":
      bundle = create_sliding_window_qwen(
        model_id=resolved_model_id,
        enable_thinking=spec.thinking_enabled,
        window_size=window_size,
        load_in_4bit=load_in_4bit,
      )
    case "performer":
      bundle = create_performer_qwen(
        model_id=resolved_model_id,
        enable_thinking=spec.thinking_enabled,
        feature_dim=feature_dim,
        redraw_interval=redraw_interval,
        load_in_4bit=load_in_4bit,
      )
    case "transformer_xl":
      if use_fallback_model:
        bundle = create_transformer_xl_fallback(
          model_id=spec.fallback_model_id or FALLBACK_TRANSFORMER_XL_MODEL_ID,
        )
      else:
        bundle = create_transformer_xl_qwen(
          model_id=resolved_model_id,
          enable_thinking=spec.thinking_enabled,
          mem_len=mem_len,
          load_in_4bit=load_in_4bit,
        )
    case "dct":
      bundle = create_dct_qwen(
        model_id=resolved_model_id,
        enable_thinking=spec.thinking_enabled,
        projection_rank=projection_rank,
        load_in_4bit=load_in_4bit,
      )
    case _:
      raise KeyError(f"Unknown context variant: {spec.name}")

  if resolved_tokenizer_id != bundle.tokenizer_id:
    bundle.tokenizer = load_tokenizer(resolved_tokenizer_id)
    bundle.tokenizer_id = resolved_tokenizer_id
  return bundle
