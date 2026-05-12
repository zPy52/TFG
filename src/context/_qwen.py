from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Callable

import torch


@dataclass(slots=True)
class ContextModelBundle:
  model: Any
  tokenizer: Any
  variant_name: str
  model_id: str
  tokenizer_id: str
  thinking_enabled: bool
  uses_shared_tokenizer: bool = True
  notes: list[str] = field(default_factory=list)


def prepare_tokenizer(tokenizer: Any) -> Any:
  if getattr(tokenizer, "pad_token", None) is None:
    if getattr(tokenizer, "eos_token", None) is not None:
      tokenizer.pad_token = tokenizer.eos_token
    elif getattr(tokenizer, "unk_token", None) is not None:
      tokenizer.pad_token = tokenizer.unk_token
  return tokenizer


def create_quantization_config(load_in_4bit: bool) -> Any | None:
  if not load_in_4bit:
    return None
  try:
    from transformers import BitsAndBytesConfig
  except Exception as exc:
    raise RuntimeError(
      "4-bit loading requires transformers BitsAndBytesConfig. "
      "Install a compatible transformers + bitsandbytes stack."
    ) from exc

  return BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
  )


def load_tokenizer(tokenizer_id: str) -> Any:
  try:
    from transformers import AutoTokenizer
  except Exception as exc:
    raise RuntimeError(
      "Transformers tokenizer APIs are unavailable in the current environment."
    ) from exc

  tokenizer = AutoTokenizer.from_pretrained(
    tokenizer_id,
    trust_remote_code=True,
  )
  return prepare_tokenizer(tokenizer)


def load_model_config(model_id: str, config_mutator: Callable[[Any], None] | None = None) -> Any:
  try:
    from transformers import AutoConfig
  except Exception as exc:
    raise RuntimeError(
      "Transformers config APIs are unavailable in the current environment."
    ) from exc

  config = AutoConfig.from_pretrained(
    model_id,
    trust_remote_code=True,
  )
  if config_mutator is not None:
    config_mutator(config)
  if hasattr(config, "use_cache"):
    config.use_cache = False
  return config


def load_causal_lm(
  model_id: str,
  *,
  config: Any | None = None,
  load_in_4bit: bool = True,
) -> Any:
  try:
    from transformers import AutoModelForCausalLM
  except Exception as exc:
    raise RuntimeError(
      "Transformers causal language model APIs are unavailable in the current environment."
    ) from exc

  model_kwargs: dict[str, Any] = {
    "trust_remote_code": True,
  }
  if config is not None:
    model_kwargs["config"] = config
  quantization_config = create_quantization_config(load_in_4bit)
  if quantization_config is not None:
    model_kwargs["quantization_config"] = quantization_config
  elif torch.cuda.is_available():
    model_kwargs["torch_dtype"] = torch.bfloat16

  if torch.cuda.is_available():
    model_kwargs["device_map"] = "auto"

  model = AutoModelForCausalLM.from_pretrained(
    model_id,
    **model_kwargs,
  )
  if hasattr(model.config, "use_cache"):
    model.config.use_cache = False
  return model


def create_qwen_bundle(
  *,
  variant_name: str,
  model_id: str,
  tokenizer_id: str,
  enable_thinking: bool,
  load_in_4bit: bool = True,
  config_mutator: Callable[[Any], None] | None = None,
  uses_shared_tokenizer: bool = True,
  notes: list[str] | None = None,
) -> ContextModelBundle:
  config = load_model_config(model_id, config_mutator=config_mutator)
  model = load_causal_lm(
    model_id,
    config=config,
    load_in_4bit=load_in_4bit,
  )
  tokenizer = load_tokenizer(tokenizer_id)
  return ContextModelBundle(
    model=model,
    tokenizer=tokenizer,
    variant_name=variant_name,
    model_id=model_id,
    tokenizer_id=tokenizer_id,
    thinking_enabled=enable_thinking,
    uses_shared_tokenizer=uses_shared_tokenizer,
    notes=list(notes or []),
  )


def apply_lora(
  model: Any,
  *,
  load_in_4bit: bool,
  gradient_checkpointing: bool,
  lora_r: int,
  lora_alpha: int,
  lora_dropout: float,
) -> Any:
  try:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
  except Exception as exc:
    raise RuntimeError(
      "LoRA/QLoRA requires `peft`. Add it to the environment before running long-context training."
    ) from exc

  if load_in_4bit:
    model = prepare_model_for_kbit_training(
      model,
      use_gradient_checkpointing=gradient_checkpointing,
    )
  elif gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
      model.enable_input_require_grads()

  target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
  ]
  lora_config = LoraConfig(
    r=lora_r,
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
    bias="none",
    target_modules=target_modules,
    task_type=TaskType.CAUSAL_LM,
  )
  return get_peft_model(model, lora_config)


def load_lora_adapter(model: Any, adapter_path: str, *, is_trainable: bool = False) -> Any:
  try:
    from peft import PeftModel
  except Exception as exc:
    raise RuntimeError(
      "Loading a saved LoRA adapter requires `peft`."
    ) from exc
  return PeftModel.from_pretrained(model, adapter_path, is_trainable=is_trainable)


def count_trainable_parameters(model: Any) -> int:
  return sum(param.numel() for param in model.parameters() if param.requires_grad)


def get_model_device(model: Any) -> torch.device:
  for param in model.parameters():
    return param.device
  return torch.device("cpu")


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
  batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
  if n_rep == 1:
    return hidden_states
  hidden_states = hidden_states[:, :, None, :, :].expand(
    batch,
    num_key_value_heads,
    n_rep,
    seq_len,
    head_dim,
  )
  return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
  left = x[..., : x.shape[-1] // 2]
  right = x[..., x.shape[-1] // 2 :]
  return torch.cat((-right, left), dim=-1)


def apply_rotary_pos_emb(
  query_states: torch.Tensor,
  key_states: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
  unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
  cos = cos.unsqueeze(unsqueeze_dim)
  sin = sin.unsqueeze(unsqueeze_dim)
  query_embed = (query_states * cos) + (rotate_half(query_states) * sin)
  key_embed = (key_states * cos) + (rotate_half(key_states) * sin)
  return query_embed, key_embed


def project_qkv(
  module: Any,
  hidden_states: torch.Tensor,
) -> tuple[tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
  input_shape = hidden_states.shape[:-1]
  hidden_shape = (*input_shape, -1, module.head_dim)

  query_states = module.q_proj(hidden_states).view(hidden_shape)
  key_states = module.k_proj(hidden_states).view(hidden_shape)
  value_states = module.v_proj(hidden_states).view(hidden_shape)

  if hasattr(module, "q_norm"):
    query_states = module.q_norm(query_states)
  if hasattr(module, "k_norm"):
    key_states = module.k_norm(key_states)

  query_states = query_states.transpose(1, 2)
  key_states = key_states.transpose(1, 2)
  value_states = value_states.transpose(1, 2)

  return input_shape, query_states, key_states, value_states


def maybe_apply_rope(
  query_states: torch.Tensor,
  key_states: torch.Tensor,
  position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
  if position_embeddings is None:
    return query_states, key_states
  cos, sin = position_embeddings
  return apply_rotary_pos_emb(query_states, key_states, cos, sin)


def maybe_update_kv_cache(
  module: Any,
  key_states: torch.Tensor,
  value_states: torch.Tensor,
  *,
  position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
  past_key_values: Any | None,
  cache_position: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
  if past_key_values is None:
    return key_states, value_states
  cache_kwargs: dict[str, Any] = {
    "cache_position": cache_position,
  }
  if position_embeddings is not None:
    cos, sin = position_embeddings
    cache_kwargs.update({"cos": cos, "sin": sin})
  key_states, value_states = past_key_values.update(
    key_states,
    value_states,
    getattr(module, "layer_idx", 0),
    cache_kwargs,
  )
  return key_states, value_states


def finalize_attention_output(
  module: Any,
  attn_output: torch.Tensor,
  input_shape: tuple[int, ...],
) -> torch.Tensor:
  attn_output = attn_output.transpose(1, 2).contiguous()
  attn_output = attn_output.reshape(*input_shape, -1).contiguous()
  return module.o_proj(attn_output)


def dense_attention(
  module: Any,
  query_states: torch.Tensor,
  key_states: torch.Tensor,
  value_states: torch.Tensor,
  attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
  key_states = repeat_kv(key_states, module.num_key_value_groups)
  value_states = repeat_kv(value_states, module.num_key_value_groups)

  attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * module.scaling
  if attention_mask is not None:
    causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = attn_weights + causal_mask
  attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
  attn_output = torch.matmul(attn_weights, value_states)
  return attn_output, attn_weights


def find_attention_modules(model: Any) -> list[Any]:
  modules: list[Any] = []
  for module in model.modules():
    if all(
      hasattr(module, attr)
      for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "head_dim", "num_key_value_groups")
    ):
      modules.append(module)
  return modules


def patch_attention_modules(
  model: Any,
  *,
  patch_name: str,
  forward_builder: Callable[[Any], Callable[..., Any]],
) -> int:
  patched = 0
  for module in find_attention_modules(model):
    if not hasattr(module, "_original_context_forward"):
      module._original_context_forward = module.forward
    module.forward = MethodType(forward_builder(module), module)
    module._long_context_patch_name = patch_name
    patched += 1
  if patched == 0:
    raise RuntimeError("No compatible Qwen attention modules were found to patch.")
  return patched


def resolve_chat_template_kwargs(tokenizer: Any, enable_thinking: bool) -> dict[str, Any]:
  if not hasattr(tokenizer, "apply_chat_template"):
    return {}
  try:
    signature = inspect.signature(tokenizer.apply_chat_template)
  except (TypeError, ValueError):
    return {}
  if "enable_thinking" in signature.parameters:
    return {"enable_thinking": enable_thinking}
  return {}


def build_needle_prompt_text(tokenizer: Any, prompt: str, enable_thinking: bool) -> str:
  if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
    messages = [{"role": "user", "content": prompt}]
    template_kwargs = {
      "tokenize": False,
      "add_generation_prompt": True,
    }
    template_kwargs.update(resolve_chat_template_kwargs(tokenizer, enable_thinking))
    try:
      return tokenizer.apply_chat_template(messages, **template_kwargs)
    except Exception:
      pass

  prefix = (
    "Think carefully about the context, then answer with only the value."
    if enable_thinking
    else "Answer with only the value."
  )
  return f"{prefix}\n\n{prompt}"


def extract_short_answer(text: str) -> str:
  cleaned = text.strip()
  if "</think>" in cleaned:
    cleaned = cleaned.split("</think>")[-1].strip()
  for token in cleaned.replace("\n", " ").split():
    stripped = token.strip(" ,.;:()[]{}\"'")
    if stripped:
      return stripped
  return cleaned
