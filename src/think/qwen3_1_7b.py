from __future__ import annotations

if __package__ in {None, ""}:
  import sys
  from pathlib import Path

  sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.context._qwen import create_qwen_bundle


MODEL_ID = "Qwen/Qwen3-1.7B"


def create_qwen3_1_7b(
  enable_thinking: bool,
  load_in_4bit: bool = True,
):
  bundle = create_qwen_bundle(
    variant_name="qwen3_1_7b",
    model_id=MODEL_ID,
    tokenizer_id=MODEL_ID,
    enable_thinking=enable_thinking,
    load_in_4bit=load_in_4bit,
    notes=["Native Qwen3-1.7B reasoning switch benchmark"],
  )
  if hasattr(bundle.model.config, "use_cache"):
    bundle.model.config.use_cache = True
  return bundle


def main() -> None:
  import sys

  from src.think.eval import main as run_eval

  run_eval(["--model", "qwen3_1_7b", *sys.argv[1:]])


if __name__ == "__main__":
  main()
