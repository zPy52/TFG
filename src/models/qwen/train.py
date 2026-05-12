import os
from datetime import datetime

# Restrict to GPU index 3 (must be set before any CUDA/torch use).
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

from typing import Dict, List, Callable, Optional

from datasets import load_dataset

from trl import GRPOTrainer, GRPOConfig
from trl.rewards import accuracy_reward

from .utils import QwenUtils
from .types import QwenAvailableDatasets
from .logging import JSONLMetricsCallback


class QwenTrainer:
  def __init__(self, model_id: str = "Qwen/Qwen3-0.6B", output_dir: str = "src/checkpoints/qwen/"):
    self.model_id = model_id
    self.output_dir = output_dir
    if not os.path.exists(self.output_dir):
      os.makedirs(self.output_dir)

  def training_datasets(self, dataset: QwenAvailableDatasets):
    """Return a HF Dataset with conversational 'prompt' and 'solution' (GRPOTrainer + accuracy_reward)."""
    match dataset:
      case 'sudoku':
        ds = load_dataset("sapientinc/sudoku-extreme", split="train")
        return QwenUtils.format_dataset(ds, "sudoku")
      case 'maze':
        ds = load_dataset("sapientinc/maze-30x30-hard-1k", split="train")
        return QwenUtils.format_dataset(ds, "maze")
      case _:
        raise ValueError(f"Unknown dataset: {dataset}")

  def train(
    self,
    datasets: List[QwenAvailableDatasets],
    epochs: int = 5,
    learning_rate: float = 2e-5,
    batch_size: int = 8,
    num_generations: int = 8,
    max_steps: int = -1,
    load_from: Optional[str] = None,
    reward_funcs: Optional[
      List[
        Callable[[List[List[Dict[str, str]]], List[str]], List[float | None]]
      ]
    ] = None,
    log_model_completions: bool = False,
    num_completions_to_print: Optional[int] = 3,
  ):
    # One JSONL per training request: checkpoints/metadata/qwen-{date}.jsonl
    metadata_dir = "checkpoints/metadata"
    run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    jsonl_path = os.path.join(metadata_dir, f"qwen-{run_date}.jsonl")
    metrics_callback = JSONLMetricsCallback(jsonl_path)

    for i, dataset in enumerate(datasets):
      model_source = (load_from or self.model_id) if i == 0 else self.output_dir

      trainer = GRPOTrainer(
        model=model_source,
        reward_funcs=reward_funcs or accuracy_reward,
        train_dataset=self.training_datasets(dataset),
        callbacks=[metrics_callback],
        args=GRPOConfig(
          # Training schedule / optimization
          learning_rate=learning_rate,
          num_train_epochs=epochs,
          max_steps=max_steps if max_steps > 0 else -1,

          # Parameters that control GRPO training (you can adapt them)
          per_device_train_batch_size=batch_size,
          num_generations=num_generations,
          max_completion_length=2048,

          # Optimizations
          optim="paged_adamw_8bit",
          use_liger_kernel=True,

          # Parameters related to reporting and saving
          output_dir=self.output_dir,
          logging_steps=5,
          # Use report_to="none" for local-only training. For HF Trackio use
          # report_to="trackio" and trackio_space_id="username/repo-name" (not a local path).
          report_to="none",
          log_completions=log_model_completions,
          num_completions_to_print=num_completions_to_print if log_model_completions else None,
        )
      )

      trainer.train()
      trainer.save_model(self.output_dir)