import argparse
import os

# Restrict to GPU index 3 (e.g. to avoid busy GPUs on a multi-GPU node).
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch

from src.models.trm import TRM, TRMTrainer


def main():
  if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

  parser = argparse.ArgumentParser(description="Train TRM on puzzle benchmarks")
  parser.add_argument("--task", type=str, default="sudoku", help="Dataset to train on: sudoku, maze")
  parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Where to save checkpoints")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--max_steps", type=int, default=-1, help="Cap optimizer steps (-1 = full epoch-based run).")
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--batch_size", type=int, default=64)
  parser.add_argument("--n_supervision", type=int, default=4, help="Deep-supervision forward passes per batch")
  parser.add_argument("--weight_decay", type=float, default=0.01)
  parser.add_argument("--warmup_steps", type=int, default=500)
  parser.add_argument("--grad_clip", type=float, default=1.0)
  parser.add_argument("--no_mixed_precision", action="store_true", help="Disable AMP")
  parser.add_argument("--logging_steps", type=int, default=20, help="Write train-loss metric every N optimizer steps")
  parser.add_argument("--eval_every_epochs", type=int, default=1, help="Run validation loss every N epochs (0 disables)")
  parser.add_argument("--eval_every_steps", type=int, default=500, help="Run validation loss every N optimizer steps (0 disables)")
  parser.add_argument("--max_train_samples", type=int, default=-1, help="Cap train split size (-1 = full split)")
  parser.add_argument("--max_val_samples", type=int, default=2048, help="Cap validation split size (-1 = full split)")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num_workers", type=int, default=4)
  parser.add_argument("--device", type=str, default=None, help="Device (default: auto-detect)")

  parser.add_argument("--vocab_size", type=int, default=256, help="Vocabulary size")
  parser.add_argument("--seq_len", type=int, default=1800, help="Max sequence length")
  parser.add_argument("--d_model", type=int, default=256, help="Hidden dimension")
  parser.add_argument("--n_heads", type=int, default=8, help="Attention heads")
  parser.add_argument("--d_ff", type=int, default=1024, help="FFN intermediate dimension")
  parser.add_argument("--dropout", type=float, default=0.1)
  parser.add_argument("--H_cycles", type=int, default=3, help="Outer recursion cycles")
  parser.add_argument("--L_cycles", type=int, default=6, help="Inner recursion cycles")
  parser.add_argument("--L_layers", type=int, default=2, help="Shared recursive block layers")

  args = parser.parse_args()

  model = TRM(
    vocab_size=args.vocab_size,
    seq_len=args.seq_len,
    d_model=args.d_model,
    n_heads=args.n_heads,
    d_ff=args.d_ff,
    dropout=args.dropout,
    H_cycles=args.H_cycles,
    L_cycles=args.L_cycles,
    L_layers=args.L_layers,
  )

  trainer = TRMTrainer(model, checkpoint_dir=args.checkpoint_dir)
  trainer.train(
    task=args.task,
    epochs=args.epochs,
    max_steps=args.max_steps,
    batch_size=args.batch_size,
    lr=args.lr,
    n_supervision=args.n_supervision,
    weight_decay=args.weight_decay,
    warmup_steps=args.warmup_steps,
    grad_clip=args.grad_clip,
    mixed_precision=not args.no_mixed_precision,
    logging_steps=args.logging_steps,
    eval_every_epochs=args.eval_every_epochs,
    eval_every_steps=args.eval_every_steps,
    max_train_samples=args.max_train_samples,
    max_val_samples=args.max_val_samples,
    seed=args.seed,
    num_workers=args.num_workers,
    device=args.device,
  )


if __name__ == "__main__":
  main()
