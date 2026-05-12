import argparse
import os

# Restrict to GPU index 3 (e.g. to avoid busy GPUs on a multi-GPU node).
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch


def main():
  # Use TF32 matmuls where available for faster training (addresses torch inductor warning).
  if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
  parser = argparse.ArgumentParser(description="Train Qwen on puzzle benchmarks")
  parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B", help="Model ID to train (default: Qwen3 0.6B)")
  parser.add_argument("--output_dir", type=str, default="src/checkpoints/qwen/", help="Where to save checkpoints and logs")
  parser.add_argument(
    "--datasets",
    type=str,
    default="sudoku,maze",
    help="Comma-separated list of datasets (default: all: sudoku,maze)",
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--lr", type=float, default=2e-5)
  parser.add_argument("--batch_size", type=int, default=8, help="Must be divisible by num_generations (default 8).")
  parser.add_argument(
    "--num_generations",
    type=int,
    default=8,
    help="Completions per prompt. Higher values increase reward variance and help GRPO get non-zero gradients (default 8).",
  )
  parser.add_argument("--max_steps", type=int, default=-1, help="Cap training steps per dataset (-1 = use epochs only). Use e.g. 500 for fast dev on full data.")
  parser.add_argument("--load_from", type=str, default=None, help="Path or model ID to load for the first dataset; later datasets use output_dir checkpoint")
  parser.add_argument("--log_completions", action="store_true", help="Print sample (prompt, model completion) pairs every logging_steps for debugging")
  parser.add_argument("--num_completions_to_print", type=int, default=3, help="When --log_completions: how many completions to print per logging step (default 3)")
  args = parser.parse_args()

  from src.models.qwen import QwenTrainer
  from src.models.qwen.rewards import (
    partial_string_reward,
    relaxed_think_format_reward,
  )

  datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]

  trainer = QwenTrainer(model_id=args.model, output_dir=args.output_dir)
  trainer.train(
    datasets=datasets,
    epochs=args.epochs,
    learning_rate=args.lr,
    batch_size=args.batch_size,
    num_generations=args.num_generations,
    max_steps=args.max_steps,
    load_from=args.load_from,
    reward_funcs=[relaxed_think_format_reward, partial_string_reward],
    log_model_completions=args.log_completions,
    num_completions_to_print=args.num_completions_to_print,
  )


if __name__ == "__main__":
  main()
