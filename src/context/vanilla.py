from __future__ import annotations

from src.context._qwen import create_qwen_bundle


def create_vanilla_qwen(
  model_id: str = "Qwen/Qwen3-1.7B",
  enable_thinking: bool = False,
  load_in_4bit: bool = True,
):
  return create_qwen_bundle(
    variant_name="vanilla",
    model_id=model_id,
    tokenizer_id=model_id,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
  )
