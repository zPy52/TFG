"""
TRM training loop with deep supervision, cosine warmup scheduler, and checkpointing.
"""

import os
import math
import json
from time import perf_counter
from datetime import datetime
from contextlib import nullcontext
from typing import Optional, Union

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from src.utils import count_parameters, get_device, get_logger, set_seed


def _first_existing_key(row: dict, keys: tuple[str, ...]) -> str:
  for key in keys:
    if key in row:
      return key
  raise KeyError(f"None of these keys exist in row: {keys}")


def _tokenize_sudoku(raw: str) -> np.ndarray:
  values = []
  for char in raw:
    if char in {".", "0"}:
      values.append(1)  # EMPTY
    elif char in "123456789":
      values.append(int(char) + 1)  # 1..9 -> 2..10
    else:
      raise ValueError(f"Unexpected sudoku character: {char!r}")
  return np.asarray(values, dtype=np.int64)


def _tokenize_maze(raw: str) -> np.ndarray:
  char_to_token = {
    "#": 1,  # WALL
    " ": 2,  # OPEN
    "S": 3,  # START
    "G": 4,  # GOAL
    "o": 5,  # PATH
  }
  return np.asarray([char_to_token.get(char, 0) for char in raw], dtype=np.int64)


def _slice_split(split: str, max_examples: int) -> str:
  if max_examples < 0:
    return split
  return f"{split}[:{max_examples}]"


class HuggingFacePuzzleDataset(Dataset):
  def __init__(self, task: str, split: str, max_examples: int = -1):
    self.task = task
    self.split = split
    split = _slice_split(split, max_examples)

    if task == "sudoku":
      self.dataset = load_dataset("sapientinc/sudoku-extreme", split=split)
      sample = self.dataset[0]
      self.problem_key = _first_existing_key(sample, ("question", "q"))
      self.solution_key = _first_existing_key(sample, ("answer", "a"))
      self.seq_len = 162
    elif task == "maze":
      self.dataset = load_dataset("sapientinc/maze-30x30-hard-1k", split=split)
      sample = self.dataset[0]
      self.problem_key = _first_existing_key(sample, ("question", "q"))
      self.solution_key = _first_existing_key(sample, ("answer", "a"))
      self.seq_len = 1800
    else:
      raise ValueError(f"Unknown dataset: {task}")

  def __len__(self) -> int:
    return len(self.dataset)

  def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
    row = self.dataset[idx]
    problem_raw = row[self.problem_key]
    solution_raw = row[self.solution_key]

    if self.task == "sudoku":
      puzzle_tokens = _tokenize_sudoku(problem_raw)
      solution_tokens = _tokenize_sudoku(solution_raw)
    else:
      puzzle_tokens = _tokenize_maze(problem_raw)
      solution_tokens = _tokenize_maze(solution_raw)

    input_ids = np.concatenate([puzzle_tokens, solution_tokens])
    labels = np.full(self.seq_len, -100, dtype=np.int64)
    labels[self.seq_len // 2:] = solution_tokens

    return {
      "input_ids": torch.from_numpy(input_ids),
      "labels": torch.from_numpy(labels),
      "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
    }


class TRMTrainer:
  def __init__(
    self,
    model: torch.nn.Module,
    *,
    checkpoint_dir: str = "checkpoints",
  ):
    self.model = model
    self.checkpoint_dir = checkpoint_dir

  def training_datasets(self, dataset: str, max_examples: int = -1) -> Dataset:
    """Return a tokenized dataset with input_ids, labels and attention_mask."""
    return HuggingFacePuzzleDataset(dataset, split="train", max_examples=max_examples)

  def validation_datasets(self, dataset: str, max_examples: int = -1) -> Dataset:
    """Return the held-out split used to track validation loss evolution."""
    return HuggingFacePuzzleDataset(dataset, split="test", max_examples=max_examples)

  def _get_scheduler(
    self,
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
  ) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
      if step < warmup_steps:
        return step / max(1, warmup_steps)
      progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
      return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
        1.0 + math.cos(math.pi * progress)
      )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

  def _append_metrics_jsonl(self, jsonl_path: str, record: dict[str, str | int | float]) -> None:
    payload = {k: str(v) for k, v in record.items()}
    payload["recorded_at"] = datetime.now().isoformat()
    with open(jsonl_path, "a", encoding="utf-8") as file:
      file.write(json.dumps(payload) + "\n")
      file.flush()

  def _evaluate_loss(
    self,
    data_loader: DataLoader,
    device: torch.device,
    n_supervision: int,
    use_amp: bool,
  ) -> float:
    self.model.eval()
    total_loss, n_losses = 0.0, 0
    with torch.no_grad():
      for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn_mask = batch["attention_mask"].to(device)

        z = None
        for _ in range(n_supervision):
          with self._autocast_context(use_amp):
            out = self.model(
              input_ids,
              labels=labels,
              attention_mask=attn_mask,
              z=z,
            )
            loss = out["loss"]

          if loss is None or not torch.isfinite(loss):
            z = None
            continue
          total_loss += loss.item()
          n_losses += 1
          z = tuple(t.detach() for t in out["z"])
    return total_loss / max(n_losses, 1)

  def _autocast_context(self, use_amp: bool):
    if not use_amp:
      return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
      return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)

  def _make_grad_scaler(self, use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
      return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)

  def _loader_kwargs(
    self,
    *,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
    pin_memory: bool,
  ) -> dict:
    kwargs = {
      "shuffle": shuffle,
      "num_workers": num_workers,
      "pin_memory": pin_memory,
      "drop_last": drop_last,
    }
    if num_workers > 0:
      kwargs["persistent_workers"] = True
      kwargs["prefetch_factor"] = 2
    return kwargs

  def train(
    self,
    *,
    task: str = "sudoku",
    epochs: int = 50,
    max_steps: int = -1,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_supervision: int = 4,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    grad_clip: float = 1.0,
    mixed_precision: bool = True,
    logging_steps: int = 20,
    eval_every_epochs: int = 1,
    eval_every_steps: int = 0,
    max_train_samples: int = -1,
    max_val_samples: int = 8192,
    seed: int = 42,
    num_workers: int = 4,
    device: Optional[Union[str, torch.device]] = None,
  ) -> torch.nn.Module:
    logger = get_logger("trm.train")
    set_seed(seed)

    if device is None:
      _device = get_device()
    elif isinstance(device, str):
      _device = torch.device(device)
    else:
      _device = device
    self.model.to(_device)
    pin_memory = _device.type == "cuda"

    train_ds = self.training_datasets(task, max_examples=max_train_samples)
    val_ds = self.validation_datasets(task, max_examples=max_val_samples)
    logger.info(f"Task: {task} | Train: {len(train_ds):,} | Validation: {len(val_ds):,}")

    train_loader = DataLoader(
      train_ds,
      batch_size=batch_size,
      **self._loader_kwargs(
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=pin_memory,
      ),
    )
    val_loader = DataLoader(
      val_ds,
      batch_size=batch_size,
      **self._loader_kwargs(
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
      ),
    )

    optimizer = AdamW(
      self.model.parameters(),
      lr=lr,
      weight_decay=weight_decay,
      betas=(0.9, 0.95),
    )
    total_steps = epochs * len(train_loader) * n_supervision
    if max_steps > 0:
      total_steps = min(total_steps, max_steps)
    scheduler = self._get_scheduler(optimizer, total_steps, warmup_steps=warmup_steps)
    use_amp = mixed_precision and _device.type == "cuda"
    scaler = self._make_grad_scaler(use_amp)

    run_name = f"trm_{task}"
    ckpt_dir = os.path.join(self.checkpoint_dir, run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    metadata_dir = "checkpoints/metadata"
    os.makedirs(metadata_dir, exist_ok=True)
    run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    jsonl_path = os.path.join(metadata_dir, f"trm-{run_date}.jsonl")
    logger.info(f"Logging metrics to {jsonl_path}")

    logger.info(
      f"Parameters: {count_parameters(self.model):,} | "
      f"H_cycles={self.model.H_cycles}, L_cycles={self.model.L_cycles}, "
      f"L_layers={self.model.L_layers}, n_supervision={n_supervision}"
    )

    global_step = 0
    reached_max_steps = False
    last_logged_train_loss = None
    for epoch in range(epochs):
      t0 = perf_counter()
      self.model.train()
      total_loss, n_batches = 0.0, 0

      progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
      for batch in progress:
        if max_steps > 0 and global_step >= max_steps:
          reached_max_steps = True
          break
        input_ids = batch["input_ids"].to(_device)
        labels = batch["labels"].to(_device)
        attn_mask = batch["attention_mask"].to(_device)

        z = None
        batch_loss = 0.0
        batch_ok = 0
        for _ in range(n_supervision):
          if max_steps > 0 and global_step >= max_steps:
            reached_max_steps = True
            break
          optimizer.zero_grad(set_to_none=True)

          with self._autocast_context(use_amp):
            out = self.model(
              input_ids,
              labels=labels,
              attention_mask=attn_mask,
              z=z,
            )
            loss = out["loss"]

          if loss is None or not torch.isfinite(loss):
            logger.warning("Non-finite loss - skipping supervision step")
            z = None
            continue

          scaler.scale(loss).backward()
          scaler.unscale_(optimizer)
          torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
          scaler.step(optimizer)
          scaler.update()
          scheduler.step()
          global_step += 1

          batch_loss += loss.item()
          batch_ok += 1
          last_logged_train_loss = loss.item()
          z = tuple(t.detach() for t in out["z"])

          if logging_steps > 0 and global_step % logging_steps == 0:
            self._append_metrics_jsonl(
              jsonl_path,
              {
                "phase": "train",
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": loss.item(),
                "lr": scheduler.get_last_lr()[0],
              },
            )
          if eval_every_steps > 0 and global_step % eval_every_steps == 0:
            val_loss = self._evaluate_loss(
              val_loader,
              device=_device,
              n_supervision=n_supervision,
              use_amp=use_amp,
            )
            self.model.train()
            self._append_metrics_jsonl(
              jsonl_path,
              {
                "phase": "validation",
                "epoch": epoch + 1,
                "global_step": global_step,
                "val_loss": val_loss,
              },
            )

        if batch_ok > 0:
          total_loss += batch_loss / batch_ok
          n_batches += 1
        progress.set_postfix(
          {
            "loss": f"{total_loss / max(n_batches, 1):.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}",
          }
        )

      elapsed = perf_counter() - t0
      epoch_train_loss = total_loss / max(n_batches, 1)
      val_loss = None
      should_run_epoch_validation = (
        len(val_ds) > 0 and (
          (eval_every_epochs > 0 and (epoch + 1) % eval_every_epochs == 0)
          or reached_max_steps
        )
      )
      if should_run_epoch_validation:
        val_loss = self._evaluate_loss(
          val_loader,
          device=_device,
          n_supervision=n_supervision,
          use_amp=use_amp,
        )
        self.model.train()
        self._append_metrics_jsonl(
          jsonl_path,
          {
            "phase": "validation",
            "epoch": epoch + 1,
            "global_step": global_step,
            "val_loss": val_loss,
          },
        )
      logger.info(
        f"Epoch {epoch + 1}/{epochs} ({elapsed:.1f}s) | "
        f"Train loss={epoch_train_loss:.4f}"
        + (f" | Val loss={val_loss:.4f}" if val_loss is not None else "")
      )

      self._append_metrics_jsonl(
        jsonl_path,
        {
          "phase": "epoch_summary",
          "epoch": epoch + 1,
          "global_step": global_step,
          "train_loss": (
            epoch_train_loss if n_batches > 0 else (
              last_logged_train_loss if last_logged_train_loss is not None else "nan"
            )
          ),
          "val_loss": val_loss if val_loss is not None else "nan",
          "lr": scheduler.get_last_lr()[0],
        },
      )

      ckpt = {
        "epoch": epoch,
        "model_state_dict": self.model.state_dict(),
        "config": self.model.config,
      }
      torch.save(ckpt, os.path.join(ckpt_dir, "latest.pt"))
      logger.info("  -> Checkpoint saved")
      if reached_max_steps:
        logger.info(f"Reached max_steps={max_steps}")
        break

    logger.info(f"Done. | Checkpoints: {ckpt_dir}")
    return self.model
