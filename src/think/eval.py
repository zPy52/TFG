from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import time

# Restrict to GPU index 3 (e.g. to avoid busy GPUs on a multi-GPU node).
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
from tqdm import tqdm

from src.context._qwen import get_model_device, load_lora_adapter, resolve_chat_template_kwargs
from src.think.data import Gsm8kConfig, extract_gsm8k_gold, format_gsm8k_messages, load_gsm8k_split
from src.think.metrics import (
  boxed_format_score,
  count_completion_tokens,
  count_reasoning_tokens,
  exact_match_score,
  extract_prediction_answer,
  peak_gpu_memory_gb,
  tokens_per_second,
)
from src.think.registry import THINKING_MODES, build_think_model, resolve_think_model


def _append_metadata_record(metadata_path: str | os.PathLike[str], record: dict) -> None:
  path = Path(metadata_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = dict(record)
  payload["recorded_at"] = datetime.now().isoformat()
  with open(path, "a", encoding="utf-8") as file:
    file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _default_metadata_path(model_name: str, run_date: str) -> str:
  if model_name == "all":
    return f"checkpoints/metadata/think-{run_date}.jsonl"
  return f"checkpoints/metadata/{model_name}-{run_date}.jsonl"


def _parse_version_tuple(version_text: str) -> tuple[int, int, int]:
  parts = [int(part) for part in re.findall(r"\d+", version_text)[:3]]
  while len(parts) < 3:
    parts.append(0)
  return tuple(parts[:3])


def _ensure_supported_transformers() -> str:
  try:
    version_text = importlib.metadata.version("transformers")
  except importlib.metadata.PackageNotFoundError as exc:
    raise RuntimeError("`transformers` is required to run `src.think.eval`.") from exc
  if _parse_version_tuple(version_text) < (4, 51, 0):
    raise RuntimeError(
      f"`src.think.eval` requires transformers>=4.51.0 for Qwen3 support, found {version_text}."
    )
  return version_text


def _set_random_seed(seed: int) -> None:
  random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  try:
    from transformers import set_seed
  except Exception:
    return
  set_seed(seed)


def _resolve_requested_specs(model_name: str, thinking_mode: str):
  if model_name == "all":
    if thinking_mode == "both":
      modes = THINKING_MODES
    else:
      modes = (thinking_mode,)
    return [
      resolve_think_model(name, mode)
      for name in ("qwen3_0_6b", "qwen3_1_7b")
      for mode in modes
    ]
  if thinking_mode == "both":
    return [resolve_think_model(model_name, mode) for mode in THINKING_MODES]
  return [resolve_think_model(model_name, thinking_mode)]


def _build_prompt_text(tokenizer, *, question: str, thinking_mode: str, enable_thinking: bool) -> str:
  messages = format_gsm8k_messages(question, thinking_mode)
  if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
    template_kwargs = {
      "tokenize": False,
      "add_generation_prompt": True,
    }
    template_kwargs.update(resolve_chat_template_kwargs(tokenizer, enable_thinking))
    return tokenizer.apply_chat_template(messages, **template_kwargs)
  text_chunks = [messages[0]["content"], "", messages[1]["content"]]
  return "\n".join(text_chunks)


def _build_progress_record(
  *,
  spec,
  config: Gsm8kConfig,
  processed_samples: int,
  total_exact: float,
  total_boxed: float,
  total_completion_tokens: int,
  total_reasoning_tokens: int,
  elapsed_seconds: float,
) -> dict:
  sample_count = max(processed_samples, 1)
  return {
    "global_step": processed_samples,
    "model": spec.name,
    "model_id": spec.model_id,
    "model_label": f"{spec.model_id} ({'thinking enabled' if spec.thinking_enabled else 'thinking disabled'})",
    "thinking_mode": "enabled" if spec.thinking_enabled else "disabled",
    "dataset": f"{config.dataset_id}:{config.subset}",
    "phase": "eval",
    "samples": processed_samples,
    "exact_match": total_exact / sample_count,
    "boxed_format_rate": total_boxed / sample_count,
    "mean_completion_tokens": total_completion_tokens / sample_count,
    "mean_reasoning_tokens": total_reasoning_tokens / sample_count,
    "tokens_per_second": tokens_per_second(total_completion_tokens, elapsed_seconds),
    "peak_gpu_memory_gb": peak_gpu_memory_gb(),
  }


def _build_eval_bundle(spec, *, load_in_4bit: bool, load_from: str | None = None):
  bundle = build_think_model(spec, load_in_4bit=load_in_4bit)
  if load_from is not None:
    bundle.model = load_lora_adapter(bundle.model, load_from, is_trainable=False)
    model_config = getattr(bundle.model, "config", None)
    if hasattr(model_config, "use_cache"):
      model_config.use_cache = True
  return bundle


def _update_progress_bar(progress_bar, record: dict) -> None:
  progress_bar.set_postfix(
    exact=f"{record['exact_match']:.3f}",
    boxed=f"{record['boxed_format_rate']:.3f}",
    tok_s=f"{record['tokens_per_second']:.1f}",
    mem=f"{record['peak_gpu_memory_gb']:.2f}G",
  )


def run_gsm8k_evaluation(
  spec,
  *,
  max_eval_samples: int,
  load_in_4bit: bool,
  metadata_path: str | None,
  load_from: str | None,
  max_new_tokens: int | None,
  logging_steps: int,
  seed: int,
  transformers_version: str,
) -> list[dict]:
  del transformers_version

  config = Gsm8kConfig(max_eval_samples=max_eval_samples)
  dataset = load_gsm8k_split(config.test_split, config)
  if len(dataset) == 0:
    raise ValueError("The selected GSM8K evaluation split is empty.")

  bundle = _build_eval_bundle(spec, load_in_4bit=load_in_4bit, load_from=load_from)
  model = bundle.model
  tokenizer = bundle.tokenizer
  device = get_model_device(model)
  model.eval()

  if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

  _set_random_seed(seed)
  generation_kwargs = {
    "do_sample": True,
    "temperature": spec.default_temperature,
    "top_p": spec.default_top_p,
    "top_k": spec.default_top_k,
    "min_p": spec.default_min_p,
    "max_new_tokens": max_new_tokens or spec.default_max_new_tokens,
    "pad_token_id": tokenizer.pad_token_id,
    "eos_token_id": tokenizer.eos_token_id,
    "use_cache": True,
  }

  total_exact = 0.0
  total_boxed = 0.0
  total_completion_tokens = 0
  total_reasoning_tokens = 0
  started_at = time.perf_counter()
  records: list[dict] = []
  progress_label = f"{spec.name} [{'thinking' if spec.thinking_enabled else 'no-think'}]"
  progress_bar = tqdm(
    dataset,
    total=len(dataset),
    desc=progress_label,
    unit="sample",
    dynamic_ncols=True,
  )

  with torch.no_grad():
    try:
      for step_index, row in enumerate(progress_bar, start=1):
        prompt_text = _build_prompt_text(
          tokenizer,
          question=row["question"],
          thinking_mode="enabled" if spec.thinking_enabled else "disabled",
          enable_thinking=spec.thinking_enabled,
        )
        encoded = tokenizer(
          prompt_text,
          return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        generated = model.generate(
          **encoded,
          **generation_kwargs,
        )
        prompt_length = encoded["input_ids"].shape[1]
        output_ids = generated[0][prompt_length:]
        completion_text = tokenizer.decode(
          output_ids,
          skip_special_tokens=True,
          clean_up_tokenization_spaces=False,
        )

        gold = extract_gsm8k_gold(row["answer"])
        prediction = extract_prediction_answer(completion_text)
        total_exact += exact_match_score(prediction, gold)
        total_boxed += boxed_format_score(completion_text)
        total_completion_tokens += count_completion_tokens(output_ids)
        total_reasoning_tokens += count_reasoning_tokens(tokenizer, output_ids)

        if step_index % max(logging_steps, 1) == 0 or step_index == len(dataset):
          record = _build_progress_record(
            spec=spec,
            config=config,
            processed_samples=step_index,
            total_exact=total_exact,
            total_boxed=total_boxed,
            total_completion_tokens=total_completion_tokens,
            total_reasoning_tokens=total_reasoning_tokens,
            elapsed_seconds=(time.perf_counter() - started_at),
          )
          record.update(
            {
              "adapter_path": load_from,
              "temperature": generation_kwargs["temperature"],
              "top_p": generation_kwargs["top_p"],
              "top_k": generation_kwargs["top_k"],
              "min_p": generation_kwargs["min_p"],
              "max_new_tokens": generation_kwargs["max_new_tokens"],
              "seed": seed,
            }
          )
          records.append(record)
          _update_progress_bar(progress_bar, record)
          if metadata_path is not None:
            _append_metadata_record(metadata_path, record)
    finally:
      progress_bar.close()

  return records


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Evaluate native Qwen3 thinking vs non-thinking on GSM8K")
  parser.add_argument("--model", type=str, default="all", choices=("qwen3_0_6b", "qwen3_1_7b", "all"))
  parser.add_argument("--thinking-mode", type=str, default="disabled", choices=("disabled", "enabled", "both"))
  parser.add_argument("--load-from", type=str, default=None, help="Optional LoRA adapter path to evaluate")
  parser.add_argument("--max_eval_samples", type=int, default=-1)
  parser.add_argument("--metadata_file", type=str, default=None)
  parser.add_argument("--logging_steps", type=int, default=10, help="Write cumulative metrics every N evaluated samples")
  parser.add_argument("--seed", type=int, default=3407)
  parser.add_argument("--max_new_tokens", type=int, default=None, help="Optional override for the mode-specific max generation length")
  parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit model loading")
  return parser


def main(argv: list[str] | None = None) -> None:
  if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

  args = _build_parser().parse_args(argv)
  transformers_version = _ensure_supported_transformers()
  run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
  metadata_path = args.metadata_file or _default_metadata_path(args.model, run_date)

  records: list[dict] = []
  for spec in _resolve_requested_specs(args.model, args.thinking_mode):
    records.extend(
      run_gsm8k_evaluation(
        spec,
        max_eval_samples=args.max_eval_samples,
        load_in_4bit=not args.no_4bit,
        metadata_path=metadata_path,
        load_from=args.load_from,
        max_new_tokens=args.max_new_tokens,
        logging_steps=args.logging_steps,
        seed=args.seed,
        transformers_version=transformers_version,
      )
    )
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  if records:
    print(json.dumps(records[-1], ensure_ascii=False))


if __name__ == "__main__":
  main()
