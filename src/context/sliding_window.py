from __future__ import annotations

from src.context._qwen import create_qwen_bundle


def create_sliding_window_qwen(
  model_id: str = "Qwen/Qwen3-1.7B",
  enable_thinking: bool = False,
  window_size: int = 512,
  load_in_4bit: bool = True,
):
  def _mutate_config(config) -> None:
    if hasattr(config, "use_sliding_window"):
      config.use_sliding_window = True
    if hasattr(config, "sliding_window"):
      config.sliding_window = window_size
    if hasattr(config, "max_window_layers") and hasattr(config, "num_hidden_layers"):
      config.max_window_layers = 0
      config.layer_types = ["sliding_attention"] * config.num_hidden_layers

  return create_qwen_bundle(
    variant_name="sliding_window",
    model_id=model_id,
    tokenizer_id=model_id,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
    config_mutator=_mutate_config,
    notes=[f"Sliding window attention enabled with window_size={window_size}."],
  )
