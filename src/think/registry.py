from __future__ import annotations

from dataclasses import dataclass

from src.think.qwen3_0_6b import create_qwen3_0_6b
from src.think.qwen3_1_7b import create_qwen3_1_7b


THINKING_MODES = ("disabled", "enabled")

_MODEL_TEMPLATES = {
  "qwen3_0_6b": {
    "model_id": "Qwen/Qwen3-0.6B",
    "params_label": "0.6B",
    "context_length": 32768,
  },
  "qwen3_1_7b": {
    "model_id": "Qwen/Qwen3-1.7B",
    "params_label": "1.7B",
    "context_length": 32768,
  },
}

_GENERATION_DEFAULTS = {
  "enabled": {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "max_new_tokens": 1024,
  },
  "disabled": {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "max_new_tokens": 256,
  },
}


@dataclass(slots=True)
class ThinkModelSpec:
  name: str
  model_id: str
  tokenizer_id: str
  params_label: str
  context_length: int
  thinking_enabled: bool
  default_temperature: float
  default_top_p: float
  default_top_k: int
  default_min_p: float
  default_max_new_tokens: int


def _build_spec(name: str, thinking_enabled: bool) -> ThinkModelSpec:
  if name not in _MODEL_TEMPLATES:
    raise KeyError(f"Unknown think model: {name}")
  template = _MODEL_TEMPLATES[name]
  defaults = _GENERATION_DEFAULTS["enabled" if thinking_enabled else "disabled"]
  return ThinkModelSpec(
    name=name,
    model_id=template["model_id"],
    tokenizer_id=template["model_id"],
    params_label=template["params_label"],
    context_length=template["context_length"],
    thinking_enabled=thinking_enabled,
    default_temperature=defaults["temperature"],
    default_top_p=defaults["top_p"],
    default_top_k=defaults["top_k"],
    default_min_p=defaults["min_p"],
    default_max_new_tokens=defaults["max_new_tokens"],
  )


def get_think_model(name: str) -> ThinkModelSpec:
  if ":" in name:
    model_name, thinking_mode = name.split(":", maxsplit=1)
    return resolve_think_model(model_name, thinking_mode)
  return _build_spec(name, thinking_enabled=False)


def resolve_think_model(name: str, thinking_mode: str) -> ThinkModelSpec:
  normalized_mode = thinking_mode.strip().lower()
  if normalized_mode not in THINKING_MODES:
    raise ValueError(
      f"Unknown thinking mode: {thinking_mode}. Expected one of {THINKING_MODES}."
    )
  return _build_spec(name, thinking_enabled=(normalized_mode == "enabled"))


def list_think_models() -> list[ThinkModelSpec]:
  return [
    _build_spec(name, thinking_enabled=(mode == "enabled"))
    for name in _MODEL_TEMPLATES
    for mode in THINKING_MODES
  ]


def build_think_model(spec: ThinkModelSpec, load_in_4bit: bool = True):
  match spec.name:
    case "qwen3_0_6b":
      return create_qwen3_0_6b(
        enable_thinking=spec.thinking_enabled,
        load_in_4bit=load_in_4bit,
      )
    case "qwen3_1_7b":
      return create_qwen3_1_7b(
        enable_thinking=spec.thinking_enabled,
        load_in_4bit=load_in_4bit,
      )
    case _:
      raise KeyError(f"Unknown think model: {spec.name}")
