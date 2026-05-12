import random

import numpy as np
import pytest
import torch

from src import utils


def test_exact_match_accuracy_averages_whole_sequence_matches():
  predictions = torch.tensor([[1, 2, 3], [1, 2, 9], [4, 5, 6]])
  targets = torch.tensor([[1, 2, 3], [1, 2, 3], [4, -100, 6]])

  assert utils.exact_match_accuracy(predictions, targets) == pytest.approx(2 / 3)


def test_exact_match_accuracy_ignores_masked_positions():
  predictions = torch.tensor([[7, 8, 0], [1, 0, 3]])
  targets = torch.tensor([[7, 8, -100], [1, -100, 3]])

  assert utils.exact_match_accuracy(predictions, targets) == 1.0


def test_cell_accuracy_counts_only_unmasked_cells():
  predictions = torch.tensor([[1, 2, 3], [4, 9, 6]])
  targets = torch.tensor([[1, -100, 0], [4, 5, 6]])

  assert utils.cell_accuracy(predictions, targets) == pytest.approx(3 / 5)


def test_cell_accuracy_returns_zero_when_everything_is_ignored():
  predictions = torch.tensor([[1, 2]])
  targets = torch.tensor([[-100, -100]])

  assert utils.cell_accuracy(predictions, targets) == 0.0


def test_augment_sudoku_preserves_shape_range_and_shared_zero_pattern():
  puzzle = np.arange(81, dtype=np.int64) % 10
  solution = puzzle.copy()
  puzzle[puzzle % 4 == 0] = 0
  solution[puzzle == 0] = 0
  rng = np.random.default_rng(1234)

  augmented_puzzle, augmented_solution = utils.augment_sudoku(puzzle, solution, rng)

  assert augmented_puzzle.shape == (81,)
  assert augmented_solution.shape == (81,)
  assert set(np.unique(augmented_puzzle)).issubset(set(range(10)))
  assert set(np.unique(augmented_solution)).issubset(set(range(10)))
  assert np.array_equal(augmented_puzzle == 0, augmented_solution == 0)


def test_dihedral_transforms_preserve_values_and_match_known_cases():
  grid = np.arange(9).reshape(3, 3)

  assert np.array_equal(utils.apply_dihedral(grid, 0), grid)
  assert np.array_equal(utils.apply_dihedral(grid, 1), np.rot90(grid, k=1))
  assert np.array_equal(utils.apply_dihedral(grid, 4), np.fliplr(grid))

  transforms = utils.all_dihedral_transforms(grid)
  assert len(transforms) == 8
  for transformed in transforms:
    assert transformed.shape == grid.shape
    assert sorted(transformed.flatten().tolist()) == sorted(grid.flatten().tolist())


def test_arc_helpers_apply_shared_color_and_geometry_transforms():
  grids = [
    np.array([[0, 1], [2, 3]], dtype=np.int64),
    np.array([[3, 2], [1, 0]], dtype=np.int64),
  ]
  rng = np.random.default_rng(99)

  recolored = utils.arc_color_permutation(grids, rng)
  geometric = utils.arc_geometric_transform(grids, 5)

  mapping = {int(old): int(new) for old, new in zip(grids[0].flatten(), recolored[0].flatten())}
  assert np.array_equal(recolored[1], np.vectorize(mapping.__getitem__)(grids[1]))
  assert np.array_equal(geometric[0], utils.apply_dihedral(grids[0], 5))
  assert np.array_equal(geometric[1], utils.apply_dihedral(grids[1], 5))


def test_set_seed_reproducibly_seeds_python_numpy_and_torch():
  utils.set_seed(777)
  first = (random.random(), np.random.random(), torch.rand(3))

  utils.set_seed(777)
  second = (random.random(), np.random.random(), torch.rand(3))

  assert first[0] == second[0]
  assert first[1] == second[1]
  assert torch.equal(first[2], second[2])


def test_count_parameters_counts_only_trainable_params():
  model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
  for parameter in model[1].parameters():
    parameter.requires_grad = False

  assert utils.count_parameters(model) == 16
