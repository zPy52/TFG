import inspect
import math
import os
from datetime import datetime
from typing import List, Optional

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer

from src.models.qwen.utils import QwenUtils
from src.models.qwen.types import QwenAvailableDatasets
from src.models.qwen.logging import JSONLMetricsCallback


class QwenUnslothTrainer:
  def __init__(
    self,
    model_id: str = "Qwen/Qwen3-0.6B",
    output_dir: str = "src/checkpoints/qwen_unsloth/",
  ):
    self.model_id = model_id
    self.output_dir = output_dir
    os.makedirs(self.output_dir, exist_ok=True)

  def training_datasets(self, dataset: QwenAvailableDatasets):
    """Return conversational dataset with `prompt` and `solution` fields."""
    match dataset:
      case "sudoku":
        ds = load_dataset("sapientinc/sudoku-extreme", split="train")
        return QwenUtils.format_dataset(ds, "sudoku")
      case "maze":
        ds = load_dataset("sapientinc/maze-30x30-hard-1k", split="train")
        return QwenUtils.format_dataset(ds, "maze")
      case _:
        raise ValueError(f"Unknown dataset: {dataset}")

  def eval_datasets(self, dataset: QwenAvailableDatasets, max_examples: int = -1):
    """Return conversational dataset for evaluation, with `prompt` and `solution` fields."""
    match dataset:
      case "sudoku":
        ds = load_dataset("sapientinc/sudoku-extreme", split="test")
        ds = self._limit_dataset(ds, max_examples)
        return QwenUtils.format_dataset(ds, "sudoku")
      case "maze":
        ds = load_dataset("sapientinc/maze-30x30-hard-1k", split="test")
        ds = self._limit_dataset(ds, max_examples)
        return QwenUtils.format_dataset(ds, "maze")
      case _:
        raise ValueError(f"Unknown dataset: {dataset}")

  @staticmethod
  def _limit_dataset(ds, max_examples: int):
    if max_examples < 0:
      return ds
    if max_examples == 0:
      return ds.select([])
    return ds.select(range(min(len(ds), max_examples)))

  @staticmethod
  def _to_sft_text_dataset(ds, tokenizer):
    """Convert `prompt` + `solution` rows to a plain text SFT dataset."""

    def _format_row(example):
      messages = list(example["prompt"])
      messages.append({"role": "assistant", "content": example["solution"]})
      text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
      )
      return {"text": text}

    ds = ds.map(_format_row)
    return ds.select_columns(["text"])

  @staticmethod
  def _resolve_training_schedule(
    train_examples: int,
    epochs: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    max_steps: int,
    max_training_hours: float,
    seconds_per_step: float,
  ) -> int:
    if max_steps > 0:
      return max_steps

    global_batch_size = max(1, batch_size * gradient_accumulation_steps)
    steps_per_epoch = max(1, math.ceil(train_examples / global_batch_size))
    target_steps = steps_per_epoch * max(1, epochs)

    if max_training_hours <= 0 or seconds_per_step <= 0:
      return -1

    budget_steps = max(1, math.floor((max_training_hours * 3600) / seconds_per_step))
    return min(target_steps, budget_steps)

  @staticmethod
  def _build_sft_config(
    output_dir: str,
    learning_rate: float,
    epochs: int,
    max_steps: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    logging_steps: int,
    eval_enabled: bool,
    eval_steps: int,
    max_seq_length: int,
  ):
    config_kwargs = {
      "output_dir": output_dir,
      "learning_rate": learning_rate,
      "num_train_epochs": epochs,
      "max_steps": max_steps if max_steps > 0 else -1,
      "per_device_train_batch_size": batch_size,
      "per_device_eval_batch_size": batch_size,
      "gradient_accumulation_steps": gradient_accumulation_steps,
      "logging_steps": logging_steps,
      "eval_strategy": "steps" if eval_enabled else "no",
      "eval_steps": eval_steps if eval_enabled else None,
      "save_strategy": "epoch",
      "report_to": "none",
      "optim": "adamw_8bit",
    }
    config_params = inspect.signature(SFTConfig.__init__).parameters
    if "dataset_text_field" in config_params:
      config_kwargs["dataset_text_field"] = "text"
    if "max_length" in config_params:
      config_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in config_params:
      config_kwargs["max_seq_length"] = max_seq_length
    return SFTConfig(**config_kwargs)

  @staticmethod
  def _build_sft_trainer(
    model,
    train_dataset,
    eval_dataset,
    tokenizer,
    args,
    max_seq_length: int,
    callbacks,
  ):
    trainer_kwargs = {
      "model": model,
      "train_dataset": train_dataset,
      "eval_dataset": eval_dataset,
      "args": args,
      "callbacks": callbacks,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
      trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
      trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params:
      trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params:
      trainer_kwargs["max_seq_length"] = max_seq_length
    elif "max_length" in trainer_params:
      trainer_kwargs["max_length"] = max_seq_length
    return SFTTrainer(**trainer_kwargs)

  def train(
    self,
    datasets: List[QwenAvailableDatasets],
    epochs: int = 3,
    learning_rate: float = 2e-5,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    max_steps: int = -1,
    max_training_hours: float = 24.0,
    seconds_per_step: float = 2.26,
    logging_steps: int = 20,
    eval_steps: int = 500,
    max_eval_samples: int = 2048,
    max_seq_length: int = 2048,
    load_from: Optional[str] = None,
    load_in_4bit: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    log_model_completions: bool = False,
    num_completions_to_print: Optional[int] = None,
  ):
    del log_model_completions
    del num_completions_to_print

    if FastLanguageModel is None:
      raise ImportError(
        "Unsloth is required for QwenUnslothTrainer. Install it with `pip install unsloth`."
      )
    if SFTTrainer is None:
      raise ImportError(
        "TRL with SFT support is required for QwenUnslothTrainer."
      )

    metadata_dir = "checkpoints/metadata"
    run_date = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    jsonl_path = os.path.join(metadata_dir, f"qwen-unsloth-{run_date}.jsonl")
    metrics_callback = JSONLMetricsCallback(jsonl_path)

    model_name = load_from or self.model_id
    model, tokenizer = FastLanguageModel.from_pretrained(
      model_name=model_name,
      max_seq_length=max_seq_length,
      load_in_4bit=load_in_4bit,
      load_in_8bit=False,
      full_finetuning=False,
    )
    model = FastLanguageModel.get_peft_model(
      model,
      r=lora_r,
      target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
      ],
      lora_alpha=lora_alpha,
      lora_dropout=lora_dropout,
      bias="none",
      use_gradient_checkpointing="unsloth",
      random_state=3407,
      max_seq_length=max_seq_length,
      use_rslora=False,
      loftq_config=None,
    )

    for dataset_name in datasets:
      train_ds = self.training_datasets(dataset_name)
      train_sft_ds = self._to_sft_text_dataset(train_ds, tokenizer)
      effective_max_steps = self._resolve_training_schedule(
        train_examples=len(train_sft_ds),
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        max_training_hours=max_training_hours,
        seconds_per_step=seconds_per_step,
      )

      eval_sft_ds = None
      if max_eval_samples != 0:
        eval_ds = self.eval_datasets(dataset_name, max_examples=max_eval_samples)
        eval_sft_ds = self._to_sft_text_dataset(eval_ds, tokenizer)

      eval_enabled = eval_sft_ds is not None and len(eval_sft_ds) > 0 and eval_steps > 0

      trainer_args = self._build_sft_config(
        output_dir=os.path.join(self.output_dir, dataset_name),
        learning_rate=learning_rate,
        epochs=epochs,
        max_steps=effective_max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_steps=logging_steps,
        eval_enabled=eval_enabled,
        eval_steps=eval_steps,
        max_seq_length=max_seq_length,
      )
      trainer = self._build_sft_trainer(
        model=model,
        train_dataset=train_sft_ds,
        eval_dataset=eval_sft_ds,
        tokenizer=tokenizer,
        args=trainer_args,
        max_seq_length=max_seq_length,
        callbacks=[metrics_callback],
      )
      trainer.train()
      trainer.save_model(self.output_dir)
      tokenizer.save_pretrained(self.output_dir)
