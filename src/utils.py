"""
Shared utilities: metrics, augmentation helpers, seeding, logging.
"""

from __future__ import annotations

import os
import random
import logging
from typing import Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
  """Set all random seeds for reproducibility."""
  random.seed(seed)
  os.environ["PYTHONHASHSEED"] = str(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
  """Return a nicely-formatted logger."""
  logger = logging.getLogger(name)
  if not logger.handlers:
    handler = logging.StreamHandler()
    fmt = logging.Formatter(
      "[%(asctime)s %(name)s %(levelname)s] %(message)s",
      datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
  logger.setLevel(level)
  return logger


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def exact_match_accuracy(
  predictions: torch.Tensor,
  targets: torch.Tensor,
  ignore_index: int = -100,
) -> float:
  """
  Compute exact-match accuracy: fraction of samples where *every*
  non-ignored position matches.

  Args:
    predictions: (batch, seq_len) predicted token ids.
    targets: (batch, seq_len) ground-truth token ids.
    ignore_index: positions in targets with this value are ignored.

  Returns:
    Accuracy in [0, 1].
  """
  mask = targets != ignore_index  # (batch, seq_len) True where we check
  # Per-position correctness, but only where mask is True
  correct = (predictions == targets) | ~mask  # (batch, seq_len)
  # A sample is correct iff all positions are correct
  sample_correct = correct.all(dim=-1)  # (batch,)
  return sample_correct.float().mean().item()


def cell_accuracy(
  predictions: torch.Tensor,
  targets: torch.Tensor,
  ignore_index: int = -100,
) -> float:
  """
  Compute per-cell (token-level) accuracy over non-ignored positions.
  """
  mask = targets != ignore_index
  if mask.sum() == 0:
    return 0.0
  correct = (predictions == targets) & mask
  return correct.sum().item() / mask.sum().item()


# ---------------------------------------------------------------------------
# Sudoku augmentation helpers
# ---------------------------------------------------------------------------

def _apply_digit_relabel(
  grid: np.ndarray, mapping: np.ndarray
) -> np.ndarray:
  """Apply a pre-computed digit relabeling mapping to a grid."""
  return mapping[grid]


def _apply_band_permute(
  grid_2d: np.ndarray,
  band_order: np.ndarray,
  row_orders: list[np.ndarray],
) -> np.ndarray:
  """
  Apply pre-computed band and within-band row permutations.
  grid_2d: (9, 9) array.
  """
  g = np.vstack([grid_2d[b * 3 : (b + 1) * 3] for b in band_order])
  for b in range(3):
    g[b * 3 : (b + 1) * 3] = g[b * 3 : (b + 1) * 3][row_orders[b]]
  return g


def _apply_stack_permute(
  grid_2d: np.ndarray,
  band_order: np.ndarray,
  row_orders: list[np.ndarray],
) -> np.ndarray:
  """Apply pre-computed stack (column) permutations."""
  return _apply_band_permute(grid_2d.T, band_order, row_orders).T


def _apply_rotate_reflect(
  grid_2d: np.ndarray, rot_k: int, do_flip: bool
) -> np.ndarray:
  """Apply a specific rotation + optional horizontal flip."""
  g = np.rot90(grid_2d, k=rot_k)
  if do_flip:
    g = np.fliplr(g)
  return g


def augment_sudoku(
  puzzle: np.ndarray,
  solution: np.ndarray,
  rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
  """
  Apply one random validity-preserving augmentation to a (puzzle, solution) pair.
  Both arrays are 1-D of length 81.
  Returns augmented (puzzle, solution) pair (1-D, length 81 each).

  The *same* random transformation is applied identically to both grids.
  """
  p2d = puzzle.reshape(9, 9).copy()
  s2d = solution.reshape(9, 9).copy()

  # 1. Generate band permutation parameters (once, shared)
  band_order = rng.permutation(3)
  row_orders = [rng.permutation(3) for _ in range(3)]
  p2d = _apply_band_permute(p2d, band_order, row_orders)
  s2d = _apply_band_permute(s2d, band_order, row_orders)

  # 2. Generate stack permutation parameters (once, shared)
  stack_order = rng.permutation(3)
  col_orders = [rng.permutation(3) for _ in range(3)]
  p2d = _apply_stack_permute(p2d, stack_order, col_orders)
  s2d = _apply_stack_permute(s2d, stack_order, col_orders)

  # 3. Rotation / reflection (same for both)
  rot_k = int(rng.integers(0, 4))
  do_flip = bool(rng.random() < 0.5)
  p2d = _apply_rotate_reflect(p2d, rot_k, do_flip)
  s2d = _apply_rotate_reflect(s2d, rot_k, do_flip)

  p = p2d.flatten()
  s = s2d.flatten()

  # 4. Digit relabeling (same mapping for both)
  perm = rng.permutation(9) + 1
  mapping = np.zeros(10, dtype=p.dtype)
  mapping[0] = 0  # empty stays empty
  for i in range(9):
    mapping[i + 1] = perm[i]
  p = _apply_digit_relabel(p, mapping)
  s = _apply_digit_relabel(s, mapping)

  return p, s


# ---------------------------------------------------------------------------
# Maze / grid dihedral augmentation helpers
# ---------------------------------------------------------------------------

def apply_dihedral(grid_2d: np.ndarray, index: int) -> np.ndarray:
  """
  Apply one of the 8 dihedral transformations.
  index 0-3: rotation by 0/90/180/270 degrees.
  index 4-7: same rotations followed by horizontal flip.
  """
  k = index % 4
  g = np.rot90(grid_2d, k=k)
  if index >= 4:
    g = np.fliplr(g)
  return np.ascontiguousarray(g)


def all_dihedral_transforms(grid_2d: np.ndarray) -> list[np.ndarray]:
  """Return all 8 dihedral transforms of a 2-D grid."""
  return [apply_dihedral(grid_2d, i) for i in range(8)]


# ---------------------------------------------------------------------------
# ARC augmentation helpers
# ---------------------------------------------------------------------------

def arc_color_permutation(
  grids: list[np.ndarray], rng: np.random.Generator
) -> list[np.ndarray]:
  """
  Apply a random permutation of colors 0-9 to a list of grids.
  Each grid is a 2-D numpy array with values 0-9.
  """
  perm = rng.permutation(10)
  mapping = np.arange(10, dtype=np.int64)
  mapping[:] = perm
  return [mapping[g] for g in grids]


def arc_geometric_transform(
  grids: list[np.ndarray], index: int
) -> list[np.ndarray]:
  """Apply the same dihedral transform to all grids in a list."""
  return [apply_dihedral(g, index) for g in grids]


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
  if torch.cuda.is_available():
    return torch.device("cuda")
  elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------

def count_parameters(model: torch.nn.Module) -> int:
  """Count trainable parameters."""
  return sum(p.numel() for p in model.parameters() if p.requires_grad)
