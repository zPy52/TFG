"""Utility functions for Qwen GRPO training."""

from functools import partial

from datasets import Dataset

from .specs import QwenSpecs
from .types import QwenAvailableDatasets


class QwenUtils:
  @staticmethod
  def make_conversation(example: dict, system_prompt: str, problem_column: str, solution_column: str) -> dict:
    """Format one example as a conversational prompt for GRPO (system + user), keeping solution for reward."""
    return {
      "prompt": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example[problem_column]},
      ],
      "solution": example[solution_column],
    }

  @staticmethod
  def format_dataset(ds: Dataset, dataset_type: QwenAvailableDatasets) -> Dataset:
    """Apply dataset-specific column renames and conversational prompt formatting. Returns HF Dataset with 'prompt' and 'solution'."""
    spec = QwenSpecs.get(dataset_type)
    ds = ds.rename_columns({spec["solution_column"]: "solution"})
    fn = partial(
      QwenUtils.make_conversation,
      system_prompt=spec["system_prompt"],
      problem_column=spec["problem_column"],
      solution_column="solution",
    )
    ds = ds.map(fn)
    return ds.select_columns(["prompt", "solution"])