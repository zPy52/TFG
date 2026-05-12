from __future__ import annotations

import math
import re

import torch


def perplexity_from_loss(loss: float) -> float:
  if not math.isfinite(loss):
    return float("nan")
  try:
    return math.exp(loss)
  except OverflowError:
    return float("inf")


def bits_per_byte_from_loss(loss: float, token_count: int, byte_count: int) -> float:
  if not math.isfinite(loss) or token_count <= 0 or byte_count <= 0:
    return float("nan")
  total_nats = loss * token_count
  return total_nats / (byte_count * math.log(2.0))


def tokens_per_second(total_tokens: int, elapsed_seconds: float) -> float:
  if total_tokens <= 0 or elapsed_seconds <= 0:
    return 0.0
  return total_tokens / elapsed_seconds


def peak_gpu_memory_gb() -> float:
  if not torch.cuda.is_available():
    return 0.0
  return torch.cuda.max_memory_allocated() / (1024 ** 3)


def normalize_generation_text(text: str) -> str:
  cleaned = text.strip()
  cleaned = re.sub(r"\s+", " ", cleaned)
  return cleaned.lower()


def exact_match_score(prediction: str, target: str) -> float:
  return float(normalize_generation_text(prediction) == normalize_generation_text(target))
