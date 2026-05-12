from __future__ import annotations

from dataclasses import dataclass
import inspect

from datasets import Dataset, load_dataset


PROMPT_TEMPLATES = {
  "enabled": (
    "You are a careful math solver. Solve the following grade-school math problem step by step. "
    "Put the final answer inside \\boxed{} and do not add anything after the box."
  ),
  "disabled": (
    "You are a precise math solver. Solve the following grade-school math problem. "
    "Return only the final answer inside \\boxed{}."
  ),
}

DATA_RULES = {
  "subset": "main",
  "few_shot": 0,
  "shuffle_seed": 3407,
  "gold_answer_source": "text after ####",
}


@dataclass(slots=True)
class Gsm8kConfig:
  dataset_id: str = "openai/gsm8k"
  subset: str = "main"
  train_split: str = "train"
  test_split: str = "test"
  max_train_samples: int = -1
  max_eval_samples: int = -1


def _limit_dataset(ds: Dataset, max_samples: int) -> Dataset:
  if max_samples < 0:
    return ds
  if max_samples == 0:
    return ds.select([])
  return ds.select(range(min(len(ds), max_samples)))


def load_gsm8k_split(split: str, config: Gsm8kConfig) -> Dataset:
  dataset = load_dataset(
    config.dataset_id,
    config.subset,
    split=split,
  )
  if split == config.test_split:
    dataset = _limit_dataset(dataset, config.max_eval_samples)
  elif split == config.train_split:
    dataset = _limit_dataset(dataset, config.max_train_samples)
  return dataset


def format_gsm8k_messages(question: str, thinking_mode: str) -> list[dict[str, str]]:
  mode = thinking_mode.strip().lower()
  if mode not in PROMPT_TEMPLATES:
    raise ValueError(f"Unknown thinking mode: {thinking_mode}")
  return [
    {"role": "system", "content": PROMPT_TEMPLATES[mode]},
    {"role": "user", "content": question.strip()},
  ]


def extract_gsm8k_gold(answer: str) -> str:
  text = answer.strip()
  if "####" in text:
    return text.split("####")[-1].strip()
  return text


def extract_gsm8k_rationale(answer: str) -> str:
  text = answer.strip()
  if "####" not in text:
    return ""
  return text.split("####", maxsplit=1)[0].strip()


def format_gsm8k_sft_target(answer: str, thinking_mode: str) -> str:
  mode = thinking_mode.strip().lower()
  if mode not in PROMPT_TEMPLATES:
    raise ValueError(f"Unknown thinking mode: {thinking_mode}")

  gold = extract_gsm8k_gold(answer)
  boxed = f"\\boxed{{{gold}}}"
  if mode == "disabled":
    return boxed

  rationale = extract_gsm8k_rationale(answer)
  return f"<think>{rationale}</think>\n{boxed}"


def _chat_template_accepts(tokenizer, parameter: str) -> bool:
  if not hasattr(tokenizer, "apply_chat_template"):
    return False
  try:
    signature = inspect.signature(tokenizer.apply_chat_template)
  except (TypeError, ValueError):
    return False
  return parameter in signature.parameters


def format_gsm8k_sft_text(
  tokenizer,
  *,
  question: str,
  answer: str,
  thinking_mode: str,
) -> str:
  mode = thinking_mode.strip().lower()
  messages = format_gsm8k_messages(question, mode)
  messages.append({
    "role": "assistant",
    "content": format_gsm8k_sft_target(answer, mode),
  })

  if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
    template_kwargs = {
      "tokenize": False,
      "add_generation_prompt": False,
    }
    if _chat_template_accepts(tokenizer, "enable_thinking"):
      template_kwargs["enable_thinking"] = mode == "enabled"
    return tokenizer.apply_chat_template(messages, **template_kwargs)

  return "\n\n".join(message["content"] for message in messages)
