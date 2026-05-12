from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from src.context import eval as context_eval
from src.context import registry as context_registry
from src.context.data import Pg19Config


class ProgressWrapper:
  def __init__(self, iterable):
    self.iterable = iterable
    self.n = -1

  def __iter__(self):
    for index, item in enumerate(self.iterable):
      self.n = index
      yield item

  def set_postfix(self, **kwargs):
    self.postfix = kwargs


def test_collate_and_move_pg19_batch_shapes_and_dtypes():
  batch = [
    {
      "input_ids": [1, 2, 0],
      "attention_mask": [1, 1, 0],
      "labels": [1, 2, -100],
      "token_count": 2,
      "byte_count": 2,
    },
    {
      "input_ids": [3, 4, 5],
      "attention_mask": [1, 1, 1],
      "labels": [3, 4, 5],
      "token_count": 3,
      "byte_count": 3,
    },
  ]

  collated = context_eval.collate_pg19_batch(batch)
  moved = context_eval.move_batch_to_device(collated, torch.device("cpu"))

  assert set(collated) == {"input_ids", "attention_mask", "labels", "token_count", "byte_count"}
  assert collated["input_ids"].shape == (2, 3)
  assert collated["input_ids"].dtype == torch.long
  assert set(moved) == {"input_ids", "attention_mask", "labels"}
  assert torch.equal(moved["input_ids"], collated["input_ids"])
  assert torch.equal(moved["attention_mask"], collated["attention_mask"])
  assert torch.equal(moved["labels"], collated["labels"])


class TinyLm(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.anchor = torch.nn.Parameter(torch.zeros(()))
    self.reset_calls = 0

  def reset_context_memory(self):
    self.reset_calls += 1

  def forward(self, input_ids, attention_mask, labels):
    del attention_mask
    loss = (input_ids.float().mean() + labels.float().mean()) * 0 + 2.0 + self.anchor
    return SimpleNamespace(loss=loss)


def test_evaluate_causal_lm_with_tiny_model_computes_weighted_metrics(monkeypatch):
  monkeypatch.setattr(context_eval, "tqdm", lambda iterable, **kwargs: ProgressWrapper(iterable))
  dataset = Dataset.from_list([
    {
      "input_ids": [1, 2, 0],
      "attention_mask": [1, 1, 0],
      "labels": [1, 2, -100],
      "token_count": 2,
      "byte_count": 4,
    },
    {
      "input_ids": [3, 4, 5],
      "attention_mask": [1, 1, 1],
      "labels": [3, 4, 5],
      "token_count": 3,
      "byte_count": 6,
    },
  ])
  bundle = SimpleNamespace(model=TinyLm())

  metrics = context_eval.evaluate_causal_lm(bundle, dataset, batch_size=1)

  assert metrics["loss"] == 2.0
  assert metrics["token_count"] == 5
  assert metrics["byte_count"] == 10
  assert metrics["tokens_per_second"] > 0
  assert metrics["peak_gpu_memory_gb"] == 0.0
  assert bundle.model.reset_calls == 2


class TinyTokenizer:
  pad_token_id = 0
  eos_token_id = 99

  def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
    del text
    del truncation
    length = min(max_length or 3, 3)
    ids = torch.arange(1, length + 1).unsqueeze(0)
    if return_tensors == "pt":
      return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    return {"input_ids": ids.squeeze(0).tolist()}

  def decode(self, token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
    del skip_special_tokens
    del clean_up_tokenization_spaces
    values = {
      10: "VALUE-00000001",
      11: "wrong",
    }
    return " ".join(values[int(token_id)] for token_id in token_ids)


class TinyGenerator(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.anchor = torch.nn.Parameter(torch.zeros(()))
    self.reset_calls = 0
    self.calls = 0

  def reset_context_memory(self):
    self.reset_calls += 1

  def generate(self, input_ids, **kwargs):
    del kwargs
    token = 10 if self.calls == 0 else 11
    self.calls += 1
    return torch.cat([input_ids, torch.tensor([[token]])], dim=1)


def test_evaluate_needle_accuracy_with_fake_generation(monkeypatch):
  monkeypatch.setattr(context_eval, "tqdm", lambda iterable, **kwargs: ProgressWrapper(iterable))
  dataset = Dataset.from_list([
    {"prompt": "p1", "answer": "VALUE-00000001"},
    {"prompt": "p2", "answer": "VALUE-00000001"},
  ])
  bundle = SimpleNamespace(model=TinyGenerator(), tokenizer=TinyTokenizer(), thinking_enabled=False)

  metrics = context_eval.evaluate_needle_accuracy(bundle, dataset, seq_len=8, max_new_tokens=1)

  assert metrics["needle_accuracy"] == 0.5
  assert metrics["tokens_per_second"] > 0
  assert metrics["peak_gpu_memory_gb"] == 0.0
  assert bundle.model.reset_calls == 2


def test_run_context_evaluation_builds_validation_and_test_records(monkeypatch):
  raw = Dataset.from_list([{"text": "book text"}])
  chunked = Dataset.from_list([{
    "input_ids": [1, 2],
    "attention_mask": [1, 1],
    "labels": [1, 2],
    "token_count": 2,
    "byte_count": 4,
  }])
  needle = Dataset.from_list([{"prompt": "p", "answer": "VALUE"}])

  monkeypatch.setattr(context_eval, "load_pg19_split", lambda *args, **kwargs: raw)
  monkeypatch.setattr(context_eval, "chunk_pg19_for_causal_lm", lambda *args, **kwargs: chunked)
  monkeypatch.setattr(context_eval, "build_pg19_needle_eval", lambda *args, **kwargs: needle)
  monkeypatch.setattr(
    context_eval,
    "evaluate_causal_lm",
    lambda *args, **kwargs: {
      "loss": 1.5,
      "token_count": 2,
      "byte_count": 4,
      "tokens_per_second": 20.0,
      "peak_gpu_memory_gb": 1.0,
    },
  )
  monkeypatch.setattr(
    context_eval,
    "evaluate_needle_accuracy",
    lambda *args, **kwargs: {
      "needle_accuracy": 1.0,
      "tokens_per_second": 3.0,
      "peak_gpu_memory_gb": 2.0,
    },
  )
  spec = context_registry.resolve_context_variant("vanilla", "disabled")

  records = context_eval.run_context_evaluation(
    bundle=SimpleNamespace(tokenizer=TinyTokenizer()),
    spec=spec,
    config=Pg19Config(max_eval_books=1, stride=2),
    eval_lengths=(4,),
    max_eval_chunks=1,
    needle_samples=1,
    per_device_eval_batch_size=1,
    max_new_tokens=1,
    metadata_path=None,
    global_step=7,
  )

  assert len(records) == 2
  assert records[0]["phase"] == "validation"
  assert records[0]["val_loss"] == 1.5
  assert "test_loss" not in records[0]
  assert records[1]["phase"] == "test"
  assert records[1]["test_loss"] == 1.5
  assert records[0]["bits_per_byte"] == pytest.approx(1.0820212806667227)
  assert records[0]["perplexity"] == pytest.approx(4.4816890703380645)
  assert records[0]["peak_gpu_memory_gb"] == 2.0
