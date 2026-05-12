from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.context._qwen import (
  apply_lora,
  count_trainable_parameters,
  get_model_device,
  load_lora_adapter,
)
from src.context.data import Pg19Config, chunk_pg19_for_causal_lm, load_pg19_split
from src.context.eval import (
  append_metadata_record,
  collate_pg19_batch,
  move_batch_to_device,
  run_context_evaluation,
)
from src.context.metrics import peak_gpu_memory_gb, tokens_per_second
from src.context.registry import build_context_model, resolve_context_variant


def _parse_lengths(raw_value: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
  if raw_value is None or not raw_value.strip():
    return default
  return tuple(int(part.strip()) for part in raw_value.split(",") if part.strip())


def _autocast_context(enabled: bool):
  if not enabled or not torch.cuda.is_available():
    return nullcontext()
  return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _default_output_dir(variant: str, thinking_mode: str, run_date: str) -> str:
  return f"checkpoints/context/{variant}-{thinking_mode}-{run_date}"


def _save_run_artifacts(output_dir: str, spec, args, trainable_params: int) -> None:
  Path(output_dir).mkdir(parents=True, exist_ok=True)
  payload = {
    "variant": spec.name,
    "thinking_mode": "enabled" if spec.thinking_enabled else "disabled",
    "base_model_id": spec.base_model_id,
    "tokenizer_id": spec.tokenizer_id,
    "max_train_length": spec.max_train_length,
    "max_eval_lengths": list(spec.max_eval_lengths),
    "cli_args": vars(args),
    "trainable_parameters": trainable_params,
  }
  with open(Path(output_dir) / "context_spec.json", "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=2, ensure_ascii=False)


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Train long-context Qwen variants on PG-19 with LoRA/QLoRA")
  parser.add_argument("--variant", type=str, required=True, help="Context variant: vanilla, sliding_window, performer, transformer_xl, dct")
  parser.add_argument("--thinking-mode", type=str, default="disabled", choices=("disabled", "enabled"))
  parser.add_argument("--model-id", type=str, default=None, help="Optional base model override")
  parser.add_argument("--tokenizer-id", type=str, default=None, help="Optional tokenizer override")
  parser.add_argument("--load-from", type=str, default=None, help="Optional adapter path or alternate base model path")
  parser.add_argument("--use-fallback-model", action="store_true", help="Use the native Transformer-XL fallback model for the transformer_xl variant")
  parser.add_argument("--output_dir", type=str, default=None, help="Where to save adapters/tokenizer/spec")
  parser.add_argument("--metadata_file", type=str, default=None, help="Optional JSONL file to append train/eval records to")
  parser.add_argument("--seq_len", type=int, default=4096)
  parser.add_argument("--eval-lengths", type=str, default=None, help="Comma-separated evaluation lengths (default: 4096,8192,16384)")
  parser.add_argument("--stride", type=int, default=2048)
  parser.add_argument("--max_train_books", type=int, default=2048)
  parser.add_argument("--max_eval_books", type=int, default=64)
  parser.add_argument("--max_train_chunks", type=int, default=-1, help="Cap the number of LM windows materialized for training")
  parser.add_argument("--max_eval_chunks", type=int, default=64, help="Cap the number of LM windows per evaluation phase and length")
  parser.add_argument("--needle_samples", type=int, default=32)
  parser.add_argument("--max_new_tokens", type=int, default=32)
  parser.add_argument("--epochs", type=int, default=1)
  parser.add_argument("--max_steps", type=int, default=-1, help="Cap optimizer steps (-1 uses the full epoch count)")
  parser.add_argument("--logging_steps", type=int, default=5)
  parser.add_argument("--per_device_train_batch_size", type=int, default=1)
  parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
  parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
  parser.add_argument("--learning_rate", type=float, default=2e-5)
  parser.add_argument("--weight_decay", type=float, default=0.01)
  parser.add_argument("--max_grad_norm", type=float, default=1.0)
  parser.add_argument("--bf16", action="store_true", help="Enable bf16 autocast on CUDA")
  parser.add_argument("--no_gradient_checkpointing", action="store_true", help="Disable gradient checkpointing")
  parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit model loading")
  parser.add_argument("--lora_r", type=int, default=16)
  parser.add_argument("--lora_alpha", type=int, default=32)
  parser.add_argument("--lora_dropout", type=float, default=0.0)
  parser.add_argument("--window_size", type=int, default=512)
  parser.add_argument("--feature_dim", type=int, default=256)
  parser.add_argument("--redraw_interval", type=int, default=1000)
  parser.add_argument("--mem_len", type=int, default=1024)
  parser.add_argument("--projection_rank", type=int, default=256)
  parser.add_argument("--skip_eval", action="store_true", help="Skip validation/test evaluation after training")
  return parser


def main() -> None:
  args = _build_parser().parse_args()

  spec = resolve_context_variant(args.variant, args.thinking_mode)
  eval_lengths = _parse_lengths(args.eval_lengths, spec.max_eval_lengths)
  spec = replace(
    spec,
    max_train_length=args.seq_len,
    max_eval_lengths=eval_lengths,
  )

  model_source = args.model_id or spec.base_model_id
  adapter_path = None
  if args.load_from:
    possible_adapter_path = Path(args.load_from) / "adapter_config.json"
    if possible_adapter_path.exists():
      adapter_path = args.load_from
    else:
      model_source = args.load_from

  bundle = build_context_model(
    spec,
    model_id=model_source,
    tokenizer_id=args.tokenizer_id,
    load_in_4bit=not args.no_4bit,
    use_fallback_model=args.use_fallback_model,
    window_size=args.window_size,
    feature_dim=args.feature_dim,
    redraw_interval=args.redraw_interval,
    mem_len=args.mem_len,
    projection_rank=args.projection_rank,
  )

  if adapter_path is not None:
    bundle.model = load_lora_adapter(bundle.model, adapter_path, is_trainable=True)
    if not args.no_gradient_checkpointing and hasattr(bundle.model, "gradient_checkpointing_enable"):
      bundle.model.gradient_checkpointing_enable()
  else:
    bundle.model = apply_lora(
      bundle.model,
      load_in_4bit=not args.no_4bit,
      gradient_checkpointing=not args.no_gradient_checkpointing,
      lora_r=args.lora_r,
      lora_alpha=args.lora_alpha,
      lora_dropout=args.lora_dropout,
    )

  run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
  output_dir = args.output_dir or _default_output_dir(args.variant, args.thinking_mode, run_date)
  metadata_path = args.metadata_file or f"checkpoints/metadata/{spec.name}-{run_date}.jsonl"
  trainable_params = count_trainable_parameters(bundle.model)
  _save_run_artifacts(output_dir, spec, args, trainable_params)

  train_config = Pg19Config(
    train_seq_len=args.seq_len,
    eval_seq_lens=eval_lengths,
    stride=args.stride,
    max_train_books=args.max_train_books,
    max_eval_books=args.max_eval_books,
  )

  train_raw_dataset = load_pg19_split(
    train_config.train_split,
    max_books=train_config.max_train_books,
    dataset_id=train_config.dataset_id,
  )
  train_dataset = chunk_pg19_for_causal_lm(
    train_raw_dataset,
    bundle.tokenizer,
    seq_len=args.seq_len,
    stride=args.stride,
    max_chunks=args.max_train_chunks,
    progress_desc="Chunking PG-19 train",
  )
  if len(train_dataset) == 0:
    raise ValueError("The PG-19 training chunker produced zero windows. Increase max_train_books or lower seq_len.")

  data_loader = DataLoader(
    train_dataset,
    batch_size=args.per_device_train_batch_size,
    shuffle=False,
    collate_fn=collate_pg19_batch,
  )

  optimizer = torch.optim.AdamW(
    (param for param in bundle.model.parameters() if param.requires_grad),
    lr=args.learning_rate,
    weight_decay=args.weight_decay,
  )

  model = bundle.model
  device = get_model_device(model)
  model.train()
  if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

  optimizer.zero_grad(set_to_none=True)
  global_step = 0
  micro_step = 0
  micro_steps_since_log = 0
  tokens_since_log = 0
  loss_since_log = 0.0
  log_started_at = time.perf_counter()
  should_stop = False

  micro_per_optimizer_step = max(args.gradient_accumulation_steps, 1)
  total_micro_steps = len(data_loader) * args.epochs
  if args.max_steps > 0:
    total_micro_steps = min(total_micro_steps, args.max_steps * micro_per_optimizer_step)
  desc = f"Train {spec.name}/{'think' if spec.thinking_enabled else 'no-think'}@{args.seq_len}"
  progress = tqdm(
    total=total_micro_steps,
    desc=desc,
    unit="micro",
    dynamic_ncols=True,
  )

  for epoch_idx in range(args.epochs):
    del epoch_idx
    for batch in data_loader:
      if hasattr(model, "reset_context_memory"):
        model.reset_context_memory()

      model_inputs = move_batch_to_device(batch, device)
      with _autocast_context(args.bf16):
        outputs = model(**model_inputs)
        loss = outputs.loss

      (loss / args.gradient_accumulation_steps).backward()
      micro_step += 1
      micro_steps_since_log += 1
      tokens_since_log += int(batch["token_count"].sum().item())
      loss_value = float(loss.detach().cpu().item())
      loss_since_log += loss_value
      progress.update(1)
      progress.set_postfix(
        step=global_step,
        loss=f"{loss_value:.3f}",
        mem=f"{peak_gpu_memory_gb():.2f}G",
      )

      if micro_step % args.gradient_accumulation_steps != 0:
        continue

      if args.max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
      optimizer.step()
      optimizer.zero_grad(set_to_none=True)
      global_step += 1

      if global_step % args.logging_steps == 0:
        elapsed = time.perf_counter() - log_started_at
        average_loss = loss_since_log / max(micro_steps_since_log, 1)
        record = {
          "variant": spec.name,
          "thinking_mode": "enabled" if spec.thinking_enabled else "disabled",
          "dataset": train_config.dataset_id,
          "phase": "train",
          "seq_len": args.seq_len,
          "global_step": global_step,
          "train_loss": average_loss,
          "tokens_per_second": tokens_per_second(tokens_since_log, elapsed),
          "peak_gpu_memory_gb": peak_gpu_memory_gb(),
        }
        append_metadata_record(metadata_path, record)
        log_started_at = time.perf_counter()
        micro_steps_since_log = 0
        tokens_since_log = 0
        loss_since_log = 0.0

      if args.max_steps > 0 and global_step >= args.max_steps:
        should_stop = True
        break

    if should_stop:
      break

  progress.close()
  Path(output_dir).mkdir(parents=True, exist_ok=True)
  if hasattr(model, "save_pretrained"):
    model.save_pretrained(output_dir)
  if hasattr(bundle.tokenizer, "save_pretrained"):
    bundle.tokenizer.save_pretrained(output_dir)

  if not args.skip_eval:
    run_context_evaluation(
      bundle,
      spec,
      config=train_config,
      eval_lengths=eval_lengths,
      max_eval_chunks=args.max_eval_chunks,
      needle_samples=args.needle_samples,
      per_device_eval_batch_size=args.per_device_eval_batch_size,
      max_new_tokens=args.max_new_tokens,
      metadata_path=metadata_path,
      global_step=global_step,
    )


if __name__ == "__main__":
  main()
