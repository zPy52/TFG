from __future__ import annotations

from dataclasses import dataclass
import re
import random

from datasets import Dataset, load_dataset
from tqdm import tqdm


TEXT_PREPROCESSING = {
  "drop_empty_text": True,
  "strip_gutenberg_header": True,
  "strip_gutenberg_footer": True,
  "keep_unicode": True,
}


@dataclass(slots=True)
class Pg19Config:
  dataset_id: str = "emozilla/pg19"
  train_split: str = "train"
  val_split: str = "validation"
  test_split: str = "test"
  train_seq_len: int = 4096
  eval_seq_lens: tuple[int, ...] = (4096, 8192, 16384)
  stride: int = 2048
  max_train_books: int = 2048
  max_eval_books: int = 64


def _resolve_text_column(dataset: Dataset) -> str:
  if "text" in dataset.column_names:
    return "text"
  for column_name in dataset.column_names:
    sample_value = dataset[0][column_name]
    if isinstance(sample_value, str):
      return column_name
  raise KeyError("Could not find a string column in the PG-19 split.")


def _strip_gutenberg_header(text: str) -> str:
  markers = (
    "*** START OF THE PROJECT GUTENBERG EBOOK",
    "*** START OF THIS PROJECT GUTENBERG EBOOK",
    "***START OF THE PROJECT GUTENBERG EBOOK",
  )
  upper_text = text.upper()
  for marker in markers:
    marker_index = upper_text.find(marker)
    if marker_index >= 0:
      next_newline = text.find("\n", marker_index)
      if next_newline >= 0:
        return text[next_newline + 1 :]
  return text


def _strip_gutenberg_footer(text: str) -> str:
  markers = (
    "*** END OF THE PROJECT GUTENBERG EBOOK",
    "*** END OF THIS PROJECT GUTENBERG EBOOK",
    "***END OF THE PROJECT GUTENBERG EBOOK",
  )
  upper_text = text.upper()
  for marker in markers:
    marker_index = upper_text.find(marker)
    if marker_index >= 0:
      return text[:marker_index]
  return text


def _preprocess_text(text: str) -> str:
  if TEXT_PREPROCESSING["strip_gutenberg_header"]:
    text = _strip_gutenberg_header(text)
  if TEXT_PREPROCESSING["strip_gutenberg_footer"]:
    text = _strip_gutenberg_footer(text)
  text = text.strip()
  text = re.sub(r"\r\n?", "\n", text)
  return text


def load_pg19_split(
  split: str,
  max_books: int = -1,
  dataset_id: str = "emozilla/pg19",
) -> Dataset:
  dataset = load_dataset(dataset_id, split=split)
  if max_books >= 0:
    dataset = dataset.select(range(min(len(dataset), max_books)))

  text_column = _resolve_text_column(dataset)

  def _prepare_row(example: dict) -> dict:
    return {"text": _preprocess_text(example[text_column])}

  dataset = dataset.map(
    _prepare_row,
    remove_columns=dataset.column_names,
    desc=f"Preprocessing {dataset_id}:{split}",
  )
  if TEXT_PREPROCESSING["drop_empty_text"]:
    dataset = dataset.filter(lambda row: bool(row["text"].strip()))
  return dataset


def chunk_pg19_for_causal_lm(
  ds: Dataset,
  tokenizer,
  seq_len: int,
  stride: int,
  max_chunks: int = -1,
  progress_desc: str | None = None,
) -> Dataset:
  if seq_len <= 1:
    raise ValueError("`seq_len` must be greater than 1 for causal LM.")
  if stride <= 0:
    raise ValueError("`stride` must be positive.")

  eos_token_id = tokenizer.eos_token_id
  pad_token_id = tokenizer.pad_token_id
  if pad_token_id is None:
    pad_token_id = eos_token_id if eos_token_id is not None else 0
  records: list[dict] = []

  rows = ds
  if progress_desc:
    rows = tqdm(ds, total=len(ds), desc=progress_desc, unit="book")

  for row_index, row in enumerate(rows):
    del row_index
    token_ids = tokenizer(
      row["text"],
      add_special_tokens=False,
    )["input_ids"]
    if eos_token_id is not None:
      token_ids = token_ids + [eos_token_id]
    if len(token_ids) < 2:
      continue

    start = 0
    while start < len(token_ids):
      chunk = token_ids[start : start + seq_len]
      valid_tokens = len(chunk)
      if valid_tokens < 2:
        break

      if valid_tokens < seq_len:
        chunk = chunk + [pad_token_id] * (seq_len - valid_tokens)
      labels = chunk[:valid_tokens] + [-100] * (seq_len - valid_tokens)
      attention_mask = [1] * valid_tokens + [0] * (seq_len - valid_tokens)
      decoded_text = tokenizer.decode(
        chunk[:valid_tokens],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
      )

      records.append(
        {
          "input_ids": chunk,
          "attention_mask": attention_mask,
          "labels": labels,
          "token_count": valid_tokens,
          "byte_count": len(decoded_text.encode("utf-8")),
        }
      )

      if max_chunks > 0 and len(records) >= max_chunks:
        return Dataset.from_list(records)

      if start + seq_len >= len(token_ids):
        break
      start += stride

  return Dataset.from_list(records)


def build_pg19_needle_eval(
  ds: Dataset,
  tokenizer,
  seq_len: int,
  n_samples: int = 128,
) -> Dataset:
  rng = random.Random(3407)
  records: list[dict] = []

  for row in ds:
    if len(records) >= n_samples:
      break

    base_text = row["text"].strip()
    if not base_text:
      continue

    key = f"KEY-{rng.randrange(10 ** 8):08d}"
    value = f"VALUE-{rng.randrange(10 ** 8):08d}"
    inserted_fact = f"{key} => {value}"

    context_budget = max(512, seq_len * 4)
    prompt = ""
    for _ in range(8):
      half_budget = max(128, context_budget // 2)
      prefix = base_text[:half_budget]
      suffix = base_text[-half_budget:]
      haystack = f"{prefix}\n\n{inserted_fact}\n\n{suffix}"
      prompt = (
        "Read the context and answer with only the requested value.\n\n"
        f"Context:\n{haystack}\n\n"
        f"Question: What is the value associated with {key}?\n"
        "Answer:"
      )
      prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
      if len(prompt_ids) <= seq_len:
        break
      context_budget = max(256, context_budget // 2)

    records.append(
      {
        "prompt": prompt,
        "answer": value,
        "key": key,
      }
    )

  return Dataset.from_list(records)
