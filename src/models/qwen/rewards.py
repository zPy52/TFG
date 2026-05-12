"""Custom reward functions for GRPO training on Sudoku/Maze (string solutions).

TRL's built-in accuracy_reward and reasoning_accuracy_reward use math_verify and
expect LaTeX/\\boxed{}; they return None or 0 for non-math solutions. For plain-string
tasks (Sudoku 81-char, Maze 900-char), use this module's string_accuracy_reward.
See: https://huggingface.co/docs/trl/grpo_trainer#using-a-custom-reward-function
"""

import re

REASONING_DELIMITER = "</think>"
MISSING_CLOSE_PENALTY = -0.25
MISSING_ANSWER_AFTER_CLOSE_PENALTY = -0.1

# TRL's think_format_reward requires text to START with <think>; many models add a preamble.
STRICT_THINK_PATTERN = re.compile(r"^<think>(?!.*<think>)(.*?)</think>.*$", re.DOTALL | re.MULTILINE)


def _normalize_for_compare(s: str) -> str:
  """Strip and remove spaces/newlines so '81 chars' or '900 chars' can be compared."""
  return "".join(s.split())


def _prefix_match_fraction(pred: str, gold: str) -> float:
  """
  Fraction of matching characters from the beginning of the strings.
  Returns 0.0 when either side is empty.
  """
  if len(pred) == 0 or len(gold) == 0:
    return 0.0
  n = min(len(pred), len(gold))
  matches = 0
  for i in range(n):
    if pred[i] != gold[i]:
      break
    matches += 1
  return matches / len(gold)


def _extract_answer_after_reasoning(
  content: str,
  reasoning_delimiters: list[str],
) -> tuple[bool, str]:
  """
  Return (has_closed_reasoning, answer_after_close).

  We only consider text after the first closing delimiter as the final answer.
  """
  first_close_idx = -1
  first_delim = ""
  for delim in reasoning_delimiters:
    idx = content.find(delim)
    if idx != -1 and (first_close_idx == -1 or idx < first_close_idx):
      first_close_idx = idx
      first_delim = delim
  if first_close_idx == -1:
    return False, ""
  answer = content[first_close_idx + len(first_delim):].strip()
  return True, answer


def _extract_answer_for_correctness(content: str, reasoning_delimiters: list[str]) -> str:
  """
  Extract an answer candidate for correctness-only rewards.

  Format enforcement belongs to relaxed_think_format_reward, so here we avoid
  adding extra structural penalties and always return the best effort candidate.
  """
  has_closed_reasoning, answer_after_close = _extract_answer_after_reasoning(content, reasoning_delimiters)
  if has_closed_reasoning:
    return answer_after_close
  # Fallback: compare against full completion with think tags stripped.
  return content.replace("<think>", "").replace(REASONING_DELIMITER, "").strip()


def string_accuracy_reward(
  completions: list[list[dict[str, str]]],
  solution: list[str],
  reasoning_delimiters: list[str] | None = None,
  **kwargs,
) -> list[float]:
  """
  Reward 1.0 if the completion's answer candidate matches the ground-truth
  solution string, otherwise 0.0. This reward is correctness-only: structural
  think-tag penalties are handled by relaxed_think_format_reward.

  Compatible with GRPOTrainer: accepts completions, solution (from dataset column),
  and **kwargs. Returns one float per completion.
  """
  if reasoning_delimiters is None:
    reasoning_delimiters = [REASONING_DELIMITER]
  contents = [c[0]["content"] for c in completions]
  rewards = []
  for content, sol in zip(contents, solution, strict=True):
    answer_text = _extract_answer_for_correctness(content, reasoning_delimiters)
    pred = _normalize_for_compare(answer_text)
    gold = _normalize_for_compare(sol.strip())
    if len(pred) == 0:
      rewards.append(0.0)
      continue
    rewards.append(1.0 if pred == gold else 0.0)
  return rewards


def relaxed_think_format_reward(
  completions: list[list[dict[str, str]]],
  **kwargs,
) -> list[float]:
  """
  Dense format reward that prioritizes proper closure and final-answer emission.
  Scores:
  - 1.0 for strict <think>...</think> followed by answer text.
  - 0.75 for non-strict but closed reasoning with answer text.
  - -0.1 for closed reasoning with no answer text.
  - -0.25 for opened but never closed reasoning.
  - -0.1 when the expected reasoning structure is absent.
  """
  rewards = []
  for c in completions:
    content = c[0]["content"]
    if STRICT_THINK_PATTERN.match(content):
      rewards.append(1.0)
      continue
    has_open = "<think>" in content
    has_close, after_close = _extract_answer_after_reasoning(content, [REASONING_DELIMITER])
    if has_open and has_close and len(after_close) > 0:
      rewards.append(0.75)
    elif has_open and has_close:
      rewards.append(MISSING_ANSWER_AFTER_CLOSE_PENALTY)
    elif has_open and not has_close:
      rewards.append(MISSING_CLOSE_PENALTY)
    else:
      rewards.append(-0.1)
  return rewards


def partial_string_reward(
  completions: list[list[dict[str, str]]],
  solution: list[str],
  reasoning_delimiters: list[str] | None = None,
  **kwargs,
) -> list[float]:
  """
  Fraction of solution characters that match (in [0, 1]). Gives a learning signal
  even when the model doesn't get the full 81/900 chars correct. Use alongside
  string_accuracy_reward or instead of it for denser rewards. This reward is
  correctness-only and does not apply structural think-tag penalties.
  """
  if reasoning_delimiters is None:
    reasoning_delimiters = [REASONING_DELIMITER]
  contents = [c[0]["content"] for c in completions]
  rewards = []
  for content, sol in zip(contents, solution, strict=True):
    answer_text = _extract_answer_for_correctness(content, reasoning_delimiters)
    gold = _normalize_for_compare(sol.strip())
    pred = _normalize_for_compare(answer_text)
    if len(pred) == 0:
      rewards.append(0.0)
      continue
    if len(gold) == 0:
      rewards.append(1.0 if len(pred) == 0 else 0.0)
      continue
    n = min(len(pred), len(gold))
    if n == 0:
      rewards.append(0.0)
      continue
    matches = sum(1 for i in range(n) if pred[i] == gold[i])
    rewards.append(matches / len(gold))
  return rewards
