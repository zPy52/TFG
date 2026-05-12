import argparse
import os

import torch


def main():
  # Restrict to GPU index 3 (e.g. to avoid busy GPUs on a multi-GPU node).
  os.environ["CUDA_VISIBLE_DEVICES"] = "3"

  if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

  parser = argparse.ArgumentParser(description="Supervised fine-tune Qwen with Unsloth")
  parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B", help="Model ID to fine-tune")
  parser.add_argument("--output_dir", type=str, default="src/checkpoints/qwen_unsloth/", help="Where to save LoRA adapters and tokenizer")
  parser.add_argument("--datasets", type=str, default="sudoku", help="Comma-separated datasets (default: sudoku,maze)")
  parser.add_argument("--epochs", type=int, default=2)
  parser.add_argument("--lr", type=float, default=2e-5)
  parser.add_argument("--batch_size", type=int, default=2)
  parser.add_argument("--grad_accum", type=int, default=8)
  parser.add_argument("--max_steps", type=int, default=-1, help="Cap training steps per dataset (-1 = epoch-based, then auto-capped by time budget)")
  parser.add_argument("--max_training_hours", type=float, default=24.0, help="Approximate wall-clock budget per dataset in hours (0 disables auto-cap)")
  parser.add_argument("--seconds_per_step", type=float, default=2.26, help="Observed seconds per optimizer step used to derive the auto-cap")
  parser.add_argument("--logging_steps", type=int, default=20, help="Write train-loss metric every N optimizer steps")
  parser.add_argument("--eval_steps", type=int, default=500, help="Run evaluation every N optimizer steps (0 disables)")
  parser.add_argument("--max_eval_samples", type=int, default=2048, help="Cap eval split size per dataset (-1 = full split, 0 disables eval)")
  parser.add_argument("--max_seq_length", type=int, default=2048)
  parser.add_argument("--load_from", type=str, default=None, help="Path or model ID to initialize from")
  parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit loading")
  parser.add_argument("--lora_r", type=int, default=16)
  parser.add_argument("--lora_alpha", type=int, default=16)
  parser.add_argument("--lora_dropout", type=float, default=0.0)
  args = parser.parse_args()

  from src.models.qwen_unsloth import QwenUnslothTrainer

  datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
  trainer = QwenUnslothTrainer(model_id=args.model, output_dir=args.output_dir)
  trainer.train(
    datasets=datasets,
    epochs=args.epochs,
    learning_rate=args.lr,
    batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    max_steps=args.max_steps,
    max_training_hours=args.max_training_hours,
    seconds_per_step=args.seconds_per_step,
    logging_steps=args.logging_steps,
    eval_steps=args.eval_steps,
    max_eval_samples=args.max_eval_samples,
    max_seq_length=args.max_seq_length,
    load_from=args.load_from,
    load_in_4bit=not args.no_4bit,
    lora_r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=args.lora_dropout,
  )


if __name__ == "__main__":
  main()
