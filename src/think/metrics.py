from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import re

import torch


BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
THINK_BLOCK_PATTERN = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)
NUMBER_FALLBACK_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")

PREDICTION_PATTERNS = [
  BOXED_PATTERN,
  re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)"),
  re.compile(r"Final answer\s*:\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE),
]


def strip_think_block(text: str) -> str:
  cleaned = text.strip()
  match = THINK_BLOCK_PATTERN.match(cleaned)
  if match is None:
    return cleaned
  return cleaned[match.end() :].strip()


def _strip_delimiters(text: str) -> str:
  cleaned = text.strip()
  cleaned = cleaned.replace("$", "")
  cleaned = cleaned.replace(",", "")
  cleaned = cleaned.replace(" ", "")
  cleaned = cleaned.rstrip(".")
  return cleaned


def _normalize_numeric_like(text: str) -> str:
  cleaned = _strip_delimiters(text)
  if not cleaned:
    return ""
  if cleaned.startswith("\\boxed{") and cleaned.endswith("}"):
    cleaned = cleaned[7:-1].strip()
    cleaned = _strip_delimiters(cleaned)
  if re.fullmatch(r"[-+]?\d+/\d+", cleaned):
    try:
      value = Fraction(cleaned)
      return f"{value.numerator}/{value.denominator}"
    except ZeroDivisionError:
      return cleaned
  if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned):
    try:
      value = Decimal(cleaned).normalize()
      normalized = format(value, "f")
      if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
      return normalized or "0"
    except InvalidOperation:
      return cleaned
  return cleaned.lower()


def extract_prediction_answer(text: str) -> str:
  cleaned = strip_think_block(text)
  for pattern in PREDICTION_PATTERNS:
    match = pattern.search(cleaned)
    if match is not None:
      return match.group(1).strip()
  numbers = NUMBER_FALLBACK_PATTERN.findall(cleaned)
  if numbers:
    return numbers[-1].strip()
  return cleaned.strip()


def exact_match_score(prediction: str, gold: str) -> float:
  return float(_normalize_numeric_like(prediction) == _normalize_numeric_like(gold))


def boxed_format_score(text: str) -> float:
  cleaned = strip_think_block(text)
  return float(BOXED_PATTERN.search(cleaned) is not None)


def _to_token_list(generated_ids) -> list[int]:
  if isinstance(generated_ids, torch.Tensor):
    return generated_ids.detach().cpu().tolist()
  return list(generated_ids)


def _find_subsequence(tokens: list[int], subsequence: list[int]) -> int:
  if not subsequence:
    return -1
  limit = len(tokens) - len(subsequence) + 1
  for idx in range(max(limit, 0)):
    if tokens[idx : idx + len(subsequence)] == subsequence:
      return idx
  return -1


def count_reasoning_tokens(tokenizer, generated_ids) -> int:
  tokens = _to_token_list(generated_ids)
  close_tokens = tokenizer.encode("</think>", add_special_tokens=False)
  close_index = _find_subsequence(tokens, close_tokens)
  if close_index < 0:
    return 0
  return close_index + len(close_tokens)


def count_completion_tokens(generated_ids) -> int:
  return len(_to_token_list(generated_ids))


def tokens_per_second(token_count: int, elapsed_seconds: float) -> float:
  if token_count <= 0 or elapsed_seconds <= 0:
    return 0.0
  return token_count / elapsed_seconds


def peak_gpu_memory_gb() -> float:
  if not torch.cuda.is_available():
    return 0.0
  return torch.cuda.max_memory_allocated() / (1024 ** 3)
