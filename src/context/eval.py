from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def _eval_compute_context():
  """Force bf16 autocast + memory-efficient SDPA backend so that full-attention
  variants do not fall back to the fp32 math kernel and OOM at long lengths.
  At 16k seq_len the math kernel materializes a B*H*L*L fp32 matrix
  (~16 GiB on Qwen3-1.7B, exactly the failure observed on the long-context run).
  """
  stack = ExitStack()
  if not torch.cuda.is_available():
    return stack
  stack.enter_context(torch.autocast(device_type="cuda", dtype=torch.bfloat16))
  sdpa_kernel = getattr(getattr(torch.nn, "attention", None), "sdpa_kernel", None)
  sdp_backend = getattr(getattr(torch.nn, "attention", None), "SDPBackend", None)
  if sdpa_kernel is not None and sdp_backend is not None:
    stack.enter_context(
      sdpa_kernel([sdp_backend.FLASH_ATTENTION, sdp_backend.EFFICIENT_ATTENTION])
    )
  else:
    legacy_ctx = getattr(getattr(torch.backends, "cuda", None), "sdp_kernel", None)
    if legacy_ctx is not None:
      stack.enter_context(
        legacy_ctx(enable_flash=True, enable_mem_efficient=True, enable_math=False)
      )
  return stack

from src.context._qwen import (
  build_needle_prompt_text,
  extract_short_answer,
  get_model_device,
  load_lora_adapter,
)
from src.context.data import (
  Pg19Config,
  build_pg19_needle_eval,
  chunk_pg19_for_causal_lm,
  load_pg19_split,
)
from src.context.metrics import (
  bits_per_byte_from_loss,
  exact_match_score,
  peak_gpu_memory_gb,
  perplexity_from_loss,
  tokens_per_second,
)
from src.context.registry import build_context_model, resolve_context_variant


def _parse_lengths(raw_value: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
  if raw_value is None or not raw_value.strip():
    return default
  return tuple(int(part.strip()) for part in raw_value.split(",") if part.strip())


def append_metadata_record(metadata_path: str | os.PathLike[str], record: dict) -> None:
  path = Path(metadata_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = dict(record)
  payload["recorded_at"] = datetime.now().isoformat()
  with open(path, "a", encoding="utf-8") as file:
    file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def collate_pg19_batch(batch: list[dict]) -> dict[str, torch.Tensor]:
  return {
    "input_ids": torch.tensor([row["input_ids"] for row in batch], dtype=torch.long),
    "attention_mask": torch.tensor([row["attention_mask"] for row in batch], dtype=torch.long),
    "labels": torch.tensor([row["labels"] for row in batch], dtype=torch.long),
    "token_count": torch.tensor([row["token_count"] for row in batch], dtype=torch.long),
    "byte_count": torch.tensor([row["byte_count"] for row in batch], dtype=torch.long),
  }


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
  return {
    "input_ids": batch["input_ids"].to(device),
    "attention_mask": batch["attention_mask"].to(device),
    "labels": batch["labels"].to(device),
  }


def evaluate_causal_lm(bundle, dataset, batch_size: int = 1) -> dict[str, float]:
  model = bundle.model
  device = get_model_device(model)
  data_loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=collate_pg19_batch,
  )

  model.eval()
  if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

  total_weighted_loss = 0.0
  total_tokens = 0
  total_bytes = 0
  started_at = time.perf_counter()

  progress = tqdm(
    data_loader,
    total=len(data_loader),
    desc="Eval LM",
    unit="batch",
    leave=False,
  )
  with torch.no_grad(), _eval_compute_context():
    for batch in progress:
      if hasattr(model, "reset_context_memory"):
        model.reset_context_memory()
      model_inputs = move_batch_to_device(batch, device)
      outputs = model(**model_inputs)
      loss = float(outputs.loss.detach().cpu().item())
      valid_tokens = int(batch["token_count"].sum().item())
      total_weighted_loss += loss * valid_tokens
      total_tokens += valid_tokens
      total_bytes += int(batch["byte_count"].sum().item())
      progress.set_postfix(
        loss=f"{(total_weighted_loss / max(total_tokens, 1)):.4f}",
        mem=f"{peak_gpu_memory_gb():.2f}G",
      )

  elapsed = time.perf_counter() - started_at
  mean_loss = total_weighted_loss / max(total_tokens, 1)
  return {
    "loss": mean_loss,
    "token_count": total_tokens,
    "byte_count": total_bytes,
    "tokens_per_second": tokens_per_second(total_tokens, elapsed),
    "peak_gpu_memory_gb": peak_gpu_memory_gb(),
  }


def evaluate_needle_accuracy(
  bundle,
  dataset,
  *,
  seq_len: int,
  max_new_tokens: int = 32,
) -> dict[str, float]:
  model = bundle.model
  tokenizer = bundle.tokenizer
  device = get_model_device(model)

  model.eval()
  if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

  total_score = 0.0
  generated_tokens = 0
  started_at = time.perf_counter()

  progress = tqdm(
    dataset,
    total=len(dataset),
    desc="Eval needle",
    unit="sample",
    leave=False,
  )
  with torch.no_grad(), _eval_compute_context():
    for row in progress:
      if hasattr(model, "reset_context_memory"):
        model.reset_context_memory()

      prompt_text = build_needle_prompt_text(
        tokenizer,
        row["prompt"],
        enable_thinking=bundle.thinking_enabled,
      )
      encoded = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=seq_len,
      )
      encoded = {key: value.to(device) for key, value in encoded.items()}
      generated = model.generate(
        **encoded,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
      )
      prompt_length = encoded["input_ids"].shape[1]
      new_tokens = generated[:, prompt_length:]
      generated_tokens += int(new_tokens.shape[1])
      completion = tokenizer.decode(
        new_tokens[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
      )
      prediction = extract_short_answer(completion)
      total_score += exact_match_score(prediction, row["answer"])
      processed = progress.n + 1
      progress.set_postfix(
        acc=f"{(total_score / max(processed, 1)):.3f}",
        mem=f"{peak_gpu_memory_gb():.2f}G",
      )

  elapsed = time.perf_counter() - started_at
  sample_count = max(len(dataset), 1)
  return {
    "needle_accuracy": total_score / sample_count,
    "tokens_per_second": tokens_per_second(generated_tokens, elapsed),
    "peak_gpu_memory_gb": peak_gpu_memory_gb(),
  }


def run_context_evaluation(
  bundle,
  spec,
  *,
  config: Pg19Config,
  eval_lengths: tuple[int, ...],
  max_eval_chunks: int,
  needle_samples: int,
  per_device_eval_batch_size: int,
  max_new_tokens: int,
  metadata_path: str | None,
  global_step: int,
  phases: tuple[str, ...] = ("validation", "test"),
) -> list[dict]:
  records: list[dict] = []
  split_lookup = {
    "validation": config.val_split,
    "test": config.test_split,
  }

  for phase in phases:
    raw_dataset = load_pg19_split(
      split_lookup[phase],
      max_books=config.max_eval_books,
      dataset_id=config.dataset_id,
    )
    for seq_len in eval_lengths:
      chunked_dataset = chunk_pg19_for_causal_lm(
        raw_dataset,
        bundle.tokenizer,
        seq_len=seq_len,
        stride=config.stride,
        max_chunks=max_eval_chunks,
        progress_desc=f"Chunking PG-19 {phase} @ {seq_len}",
      )
      if len(chunked_dataset) == 0:
        continue

      lm_metrics = evaluate_causal_lm(
        bundle,
        chunked_dataset,
        batch_size=per_device_eval_batch_size,
      )
      needle_dataset = build_pg19_needle_eval(
        raw_dataset,
        bundle.tokenizer,
        seq_len=seq_len,
        n_samples=needle_samples,
      )
      needle_metrics = evaluate_needle_accuracy(
        bundle,
        needle_dataset,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
      )

      record = {
        "variant": spec.name,
        "thinking_mode": "enabled" if spec.thinking_enabled else "disabled",
        "dataset": config.dataset_id,
        "phase": phase,
        "seq_len": seq_len,
        "global_step": global_step,
        "loss": lm_metrics["loss"],
        "bits_per_byte": bits_per_byte_from_loss(
          lm_metrics["loss"],
          lm_metrics["token_count"],
          lm_metrics["byte_count"],
        ),
        "perplexity": perplexity_from_loss(lm_metrics["loss"]),
        "needle_accuracy": needle_metrics["needle_accuracy"],
        "tokens_per_second": lm_metrics["tokens_per_second"],
        "peak_gpu_memory_gb": max(
          lm_metrics["peak_gpu_memory_gb"],
          needle_metrics["peak_gpu_memory_gb"],
        ),
      }
      if phase == "validation":
        record["val_loss"] = lm_metrics["loss"]
      elif phase == "test":
        record["test_loss"] = lm_metrics["loss"]

      records.append(record)
      if metadata_path is not None:
        append_metadata_record(metadata_path, record)

  return records


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Evaluate long-context Qwen variants on PG-19")
  parser.add_argument("--variant", type=str, required=True, help="Context variant: vanilla, sliding_window, performer, transformer_xl, dct")
  parser.add_argument("--thinking-mode", type=str, default="disabled", choices=("disabled", "enabled"))
  parser.add_argument("--model-id", type=str, default=None, help="Optional base model override")
  parser.add_argument("--tokenizer-id", type=str, default=None, help="Optional tokenizer override")
  parser.add_argument("--load-from", type=str, default=None, help="Optional adapter path or model path to evaluate")
  parser.add_argument("--use-fallback-model", action="store_true", help="Use the native Transformer-XL fallback model for the transformer_xl variant")
  parser.add_argument("--window_size", type=int, default=512)
  parser.add_argument("--feature_dim", type=int, default=256)
  parser.add_argument("--redraw_interval", type=int, default=1000)
  parser.add_argument("--mem_len", type=int, default=1024)
  parser.add_argument("--projection_rank", type=int, default=256)
  parser.add_argument("--seq_len", type=int, default=4096, help="Train-time reference length stored in the spec")
  parser.add_argument("--eval-lengths", type=str, default=None, help="Comma-separated evaluation lengths (default: 4096,8192,16384)")
  parser.add_argument("--stride", type=int, default=2048)
  parser.add_argument("--max_eval_books", type=int, default=64)
  parser.add_argument("--max_eval_chunks", type=int, default=64, help="Cap the number of LM windows per phase and length")
  parser.add_argument("--needle_samples", type=int, default=32)
  parser.add_argument("--max_new_tokens", type=int, default=32)
  parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
  parser.add_argument("--metadata_file", type=str, default=None, help="Optional JSONL file to append evaluation records to")
  parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit model loading")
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
  if args.load_from and not Path(args.load_from, "adapter_config.json").exists():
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

  if args.load_from and Path(args.load_from, "adapter_config.json").exists():
    bundle.model = load_lora_adapter(bundle.model, args.load_from, is_trainable=False)

  metadata_path = args.metadata_file
  if metadata_path is None:
    run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    metadata_path = f"checkpoints/metadata/{spec.name}-{run_date}.jsonl"

  config = Pg19Config(
    train_seq_len=args.seq_len,
    eval_seq_lens=eval_lengths,
    stride=args.stride,
    max_eval_books=args.max_eval_books,
  )

  run_context_evaluation(
    bundle,
    spec,
    config=config,
    eval_lengths=eval_lengths,
    max_eval_chunks=args.max_eval_chunks,
    needle_samples=args.needle_samples,
    per_device_eval_batch_size=args.per_device_eval_batch_size,
    max_new_tokens=args.max_new_tokens,
    metadata_path=metadata_path,
    global_step=0,
  )


if __name__ == "__main__":
  main()
