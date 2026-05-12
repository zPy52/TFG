from __future__ import annotations

import argparse
from datetime import datetime
import gc
import inspect
import json
from pathlib import Path
import time
from typing import Any

import torch

from src.context._qwen import apply_lora, count_trainable_parameters
from src.think.data import Gsm8kConfig, format_gsm8k_sft_text, load_gsm8k_split
from src.think.eval import (
  _append_metadata_record,
  _ensure_supported_transformers,
  _resolve_requested_specs,
  _set_random_seed,
  run_gsm8k_evaluation,
)
from src.think.metrics import peak_gpu_memory_gb
from src.think.registry import build_think_model


def _default_metadata_path(run_date: str) -> str:
  return f"checkpoints/metadata/think-train-{run_date}.jsonl"


def _default_output_dir(model_name: str, thinking_mode: str, run_date: str) -> str:
  return f"checkpoints/think/{model_name}-{thinking_mode}-{run_date}"


def _number_or_none(value: Any) -> float | None:
  if value is None:
    return None
  try:
    return float(value)
  except (TypeError, ValueError):
    return None


def _save_run_artifacts(output_dir: str, spec, args, trainable_params: int) -> None:
  Path(output_dir).mkdir(parents=True, exist_ok=True)
  payload = {
    "model": spec.name,
    "model_id": spec.model_id,
    "tokenizer_id": spec.tokenizer_id,
    "thinking_mode": "enabled" if spec.thinking_enabled else "disabled",
    "dataset": "openai/gsm8k:main",
    "cli_args": vars(args),
    "trainable_parameters": trainable_params,
  }
  with open(Path(output_dir) / "think_spec.json", "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=2, ensure_ascii=False)


def _format_sft_dataset(dataset, tokenizer, thinking_mode: str):
  def _format_row(row):
    return {
      "text": format_gsm8k_sft_text(
        tokenizer,
        question=row["question"],
        answer=row["answer"],
        thinking_mode=thinking_mode,
      )
    }

  return dataset.map(
    _format_row,
    remove_columns=dataset.column_names,
    desc=f"Formatting GSM8K train [{thinking_mode}]",
  )


class ThinkTrainMetricsCallback:
  def __init__(
    self,
    *,
    metadata_path: str,
    spec,
    config: Gsm8kConfig,
    train_samples: int,
    trainable_params: int,
  ):
    self.metadata_path = metadata_path
    self.spec = spec
    self.config = config
    self.train_samples = train_samples
    self.trainable_params = trainable_params
    self.last_step = 0
    self.last_log_at = time.perf_counter()

  def __getattr__(self, name: str):
    if name.startswith("on_"):
      return self._noop
    raise AttributeError(name)

  def _noop(self, *args, **kwargs):
    del args
    del kwargs
    return None

  def on_log(self, args, state, control, logs=None, **kwargs):
    del args
    del control
    del kwargs
    if not logs or "loss" not in logs:
      return

    now = time.perf_counter()
    step_delta = max(int(state.global_step) - self.last_step, 0)
    elapsed = max(now - self.last_log_at, 1e-9)
    self.last_step = int(state.global_step)
    self.last_log_at = now

    record = {
      "global_step": int(state.global_step),
      "model": self.spec.name,
      "model_id": self.spec.model_id,
      "model_label": f"{self.spec.model_id} ({'thinking enabled' if self.spec.thinking_enabled else 'thinking disabled'})",
      "thinking_mode": "enabled" if self.spec.thinking_enabled else "disabled",
      "dataset": f"{self.config.dataset_id}:{self.config.subset}",
      "phase": "train",
      "samples": self.train_samples,
      "epoch": _number_or_none(logs.get("epoch")) or _number_or_none(state.epoch),
      "train_loss": _number_or_none(logs.get("loss")),
      "learning_rate": _number_or_none(logs.get("learning_rate")),
      "steps_per_second": step_delta / elapsed if step_delta > 0 else 0.0,
      "tokens_per_second": _number_or_none(logs.get("train_tokens_per_second")) or 0.0,
      "peak_gpu_memory_gb": peak_gpu_memory_gb(),
      "trainable_parameters": self.trainable_params,
    }
    _append_metadata_record(self.metadata_path, record)


def _build_sft_config(
  *,
  output_dir: str,
  learning_rate: float,
  epochs: int,
  max_steps: int,
  batch_size: int,
  gradient_accumulation_steps: int,
  logging_steps: int,
  max_seq_length: int,
  bf16: bool,
  load_in_4bit: bool,
):
  from trl import SFTConfig

  config_kwargs = {
    "output_dir": output_dir,
    "learning_rate": learning_rate,
    "num_train_epochs": epochs,
    "max_steps": max_steps if max_steps > 0 else -1,
    "per_device_train_batch_size": batch_size,
    "gradient_accumulation_steps": gradient_accumulation_steps,
    "logging_steps": logging_steps,
    "save_strategy": "no",
    "report_to": "none",
    "optim": "adamw_8bit" if load_in_4bit else "adamw_torch",
    "bf16": bf16,
  }
  config_params = inspect.signature(SFTConfig.__init__).parameters
  if "dataset_text_field" in config_params:
    config_kwargs["dataset_text_field"] = "text"
  if "packing" in config_params:
    config_kwargs["packing"] = False
  if "max_length" in config_params:
    config_kwargs["max_length"] = max_seq_length
  elif "max_seq_length" in config_params:
    config_kwargs["max_seq_length"] = max_seq_length
  return SFTConfig(**config_kwargs)


def _build_sft_trainer(
  *,
  model,
  train_dataset,
  tokenizer,
  args,
  max_seq_length: int,
  callbacks,
):
  from trl import SFTTrainer

  trainer_kwargs = {
    "model": model,
    "train_dataset": train_dataset,
    "args": args,
    "callbacks": callbacks,
  }
  trainer_params = inspect.signature(SFTTrainer.__init__).parameters
  if "processing_class" in trainer_params:
    trainer_kwargs["processing_class"] = tokenizer
  elif "tokenizer" in trainer_params:
    trainer_kwargs["tokenizer"] = tokenizer
  if "dataset_text_field" in trainer_params:
    trainer_kwargs["dataset_text_field"] = "text"
  if "max_seq_length" in trainer_params:
    trainer_kwargs["max_seq_length"] = max_seq_length
  elif "max_length" in trainer_params:
    trainer_kwargs["max_length"] = max_seq_length
  return SFTTrainer(**trainer_kwargs)


def run_think_training(
  spec,
  *,
  output_dir: str,
  metadata_path: str,
  max_train_samples: int,
  max_eval_samples: int,
  epochs: int,
  max_steps: int,
  learning_rate: float,
  per_device_train_batch_size: int,
  gradient_accumulation_steps: int,
  logging_steps: int,
  max_seq_length: int,
  load_in_4bit: bool,
  lora_r: int,
  lora_alpha: int,
  lora_dropout: float,
  gradient_checkpointing: bool,
  bf16: bool,
  max_new_tokens: int | None,
  eval_logging_steps: int,
  seed: int,
  skip_eval: bool,
  transformers_version: str,
  cli_args,
) -> None:
  mode = "enabled" if spec.thinking_enabled else "disabled"
  config = Gsm8kConfig(
    max_train_samples=max_train_samples,
    max_eval_samples=max_eval_samples,
  )
  train_raw_dataset = load_gsm8k_split(config.train_split, config)
  if len(train_raw_dataset) == 0:
    raise ValueError("The selected GSM8K training split is empty.")

  _set_random_seed(seed)
  bundle = build_think_model(spec, load_in_4bit=load_in_4bit)
  if hasattr(bundle.model.config, "use_cache"):
    bundle.model.config.use_cache = False

  bundle.model = apply_lora(
    bundle.model,
    load_in_4bit=load_in_4bit,
    gradient_checkpointing=gradient_checkpointing,
    lora_r=lora_r,
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
  )
  trainable_params = count_trainable_parameters(bundle.model)
  _save_run_artifacts(output_dir, spec, cli_args, trainable_params)

  train_dataset = _format_sft_dataset(train_raw_dataset, bundle.tokenizer, mode)
  trainer_args = _build_sft_config(
    output_dir=output_dir,
    learning_rate=learning_rate,
    epochs=epochs,
    max_steps=max_steps,
    batch_size=per_device_train_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    logging_steps=logging_steps,
    max_seq_length=max_seq_length,
    bf16=bf16,
    load_in_4bit=load_in_4bit,
  )
  metrics_callback = ThinkTrainMetricsCallback(
    metadata_path=metadata_path,
    spec=spec,
    config=config,
    train_samples=len(train_raw_dataset),
    trainable_params=trainable_params,
  )
  trainer = _build_sft_trainer(
    model=bundle.model,
    train_dataset=train_dataset,
    tokenizer=bundle.tokenizer,
    args=trainer_args,
    max_seq_length=max_seq_length,
    callbacks=[metrics_callback],
  )

  trainer.train()
  trainer.save_model(output_dir)
  if hasattr(bundle.tokenizer, "save_pretrained"):
    bundle.tokenizer.save_pretrained(output_dir)

  del trainer
  del bundle
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()

  if skip_eval:
    return

  run_gsm8k_evaluation(
    spec,
    max_eval_samples=max_eval_samples,
    load_in_4bit=load_in_4bit,
    metadata_path=metadata_path,
    load_from=output_dir,
    max_new_tokens=max_new_tokens,
    logging_steps=eval_logging_steps,
    seed=seed,
    transformers_version=transformers_version,
  )


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Train Qwen3 thinking vs non-thinking on GSM8K")
  parser.add_argument("--model", type=str, default="all", choices=("qwen3_0_6b", "qwen3_1_7b", "all"))
  parser.add_argument("--thinking-mode", type=str, default="both", choices=("disabled", "enabled", "both"))
  parser.add_argument("--output_dir", type=str, default=None, help="Where to save a single run; only valid for one model/mode")
  parser.add_argument("--metadata_file", type=str, default=None, help="Optional JSONL file to append train/eval records to")
  parser.add_argument("--max_train_samples", type=int, default=-1)
  parser.add_argument("--max_eval_samples", type=int, default=-1)
  parser.add_argument("--epochs", type=int, default=1)
  parser.add_argument("--max_steps", type=int, default=-1, help="Cap optimizer steps (-1 uses the full epoch count)")
  parser.add_argument("--learning_rate", type=float, default=2e-5)
  parser.add_argument("--per_device_train_batch_size", type=int, default=2)
  parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
  parser.add_argument("--logging_steps", type=int, default=10)
  parser.add_argument("--eval_logging_steps", type=int, default=10)
  parser.add_argument("--max_seq_length", type=int, default=2048)
  parser.add_argument("--max_new_tokens", type=int, default=None, help="Optional override for eval generation length")
  parser.add_argument("--seed", type=int, default=3407)
  parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit model loading")
  parser.add_argument("--lora_r", type=int, default=16)
  parser.add_argument("--lora_alpha", type=int, default=32)
  parser.add_argument("--lora_dropout", type=float, default=0.0)
  parser.add_argument("--no_gradient_checkpointing", action="store_true", help="Disable gradient checkpointing")
  parser.add_argument("--bf16", action="store_true", help="Enable bf16 training")
  parser.add_argument("--skip_eval", action="store_true", help="Skip GSM8K test evaluation after training")
  return parser


def main(argv: list[str] | None = None) -> None:
  if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

  args = _build_parser().parse_args(argv)
  transformers_version = _ensure_supported_transformers()
  run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
  metadata_path = args.metadata_file or _default_metadata_path(run_date)
  specs = _resolve_requested_specs(args.model, args.thinking_mode)

  if args.output_dir is not None and len(specs) > 1:
    raise ValueError("--output_dir can only be used when exactly one model/mode is selected.")

  for spec in specs:
    mode = "enabled" if spec.thinking_enabled else "disabled"
    output_dir = args.output_dir or _default_output_dir(spec.name, mode, run_date)
    run_think_training(
      spec,
      output_dir=output_dir,
      metadata_path=metadata_path,
      max_train_samples=args.max_train_samples,
      max_eval_samples=args.max_eval_samples,
      epochs=args.epochs,
      max_steps=args.max_steps,
      learning_rate=args.learning_rate,
      per_device_train_batch_size=args.per_device_train_batch_size,
      gradient_accumulation_steps=args.gradient_accumulation_steps,
      logging_steps=args.logging_steps,
      max_seq_length=args.max_seq_length,
      load_in_4bit=not args.no_4bit,
      lora_r=args.lora_r,
      lora_alpha=args.lora_alpha,
      lora_dropout=args.lora_dropout,
      gradient_checkpointing=not args.no_gradient_checkpointing,
      bf16=args.bf16,
      max_new_tokens=args.max_new_tokens,
      eval_logging_steps=args.eval_logging_steps,
      seed=args.seed,
      skip_eval=args.skip_eval,
      transformers_version=transformers_version,
      cli_args=args,
    )
    if torch.cuda.is_available():
      torch.cuda.empty_cache()


if __name__ == "__main__":
  main()
