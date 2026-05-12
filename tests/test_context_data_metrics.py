import math

import pytest
from datasets import Dataset

from src.context import data
from src.context import metrics


class FakeTokenizer:
  eos_token_id = 1000
  pad_token_id = 0

  def __call__(self, text: str, add_special_tokens: bool = False):
    del add_special_tokens
    return {"input_ids": [ord(char) for char in text]}

  def decode(
    self,
    token_ids,
    skip_special_tokens: bool = False,
    clean_up_tokenization_spaces: bool = False,
  ):
    del skip_special_tokens
    del clean_up_tokenization_spaces
    return "".join(chr(token_id) for token_id in token_ids if token_id < 128)


def test_preprocess_text_strips_gutenberg_wrappers_and_normalizes_newlines():
  raw = (
    "metadata\r\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n"
    "  Body line\rSecond line  \r\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\r\nfooter"
  )

  assert data._preprocess_text(raw) == "Body line\nSecond line"


def test_resolve_text_column_prefers_text_then_first_string_column():
  with_text = Dataset.from_list([{"text": "book", "other": 1}])
  fallback = Dataset.from_list([{"id": 1, "body": "book"}])

  assert data._resolve_text_column(with_text) == "text"
  assert data._resolve_text_column(fallback) == "body"


def test_resolve_text_column_raises_when_no_string_column_exists():
  dataset = Dataset.from_list([{"id": 1, "tokens": [1, 2, 3]}])

  with pytest.raises(KeyError):
    data._resolve_text_column(dataset)


def test_chunk_pg19_validates_sequence_and_stride():
  dataset = Dataset.from_list([{"text": "abc"}])

  with pytest.raises(ValueError, match="seq_len"):
    data.chunk_pg19_for_causal_lm(dataset, FakeTokenizer(), seq_len=1, stride=1)
  with pytest.raises(ValueError, match="stride"):
    data.chunk_pg19_for_causal_lm(dataset, FakeTokenizer(), seq_len=4, stride=0)


def test_chunk_pg19_builds_padded_causal_lm_records():
  dataset = Dataset.from_list([{"text": "abc"}])

  chunked = data.chunk_pg19_for_causal_lm(
    dataset,
    FakeTokenizer(),
    seq_len=5,
    stride=5,
  )

  assert len(chunked) == 1
  row = chunked[0]
  assert row["input_ids"] == [97, 98, 99, 1000, 0]
  assert row["labels"] == [97, 98, 99, 1000, -100]
  assert row["attention_mask"] == [1, 1, 1, 1, 0]
  assert row["token_count"] == 4
  assert row["byte_count"] == 3


def test_chunk_pg19_respects_max_chunks_and_overlapping_stride():
  dataset = Dataset.from_list([{"text": "abcdef"}])

  chunked = data.chunk_pg19_for_causal_lm(
    dataset,
    FakeTokenizer(),
    seq_len=4,
    stride=2,
    max_chunks=2,
  )

  assert len(chunked) == 2
  assert chunked[0]["input_ids"] == [97, 98, 99, 100]
  assert chunked[1]["input_ids"] == [99, 100, 101, 102]


def test_build_pg19_needle_eval_is_deterministic_and_limited():
  dataset = Dataset.from_list([
    {"text": "a" * 500},
    {"text": "b" * 500},
    {"text": "c" * 500},
  ])

  first = data.build_pg19_needle_eval(dataset, FakeTokenizer(), seq_len=256, n_samples=2)
  second = data.build_pg19_needle_eval(dataset, FakeTokenizer(), seq_len=256, n_samples=2)

  assert len(first) == 2
  assert first[0]["key"].startswith("KEY-")
  assert first[0]["answer"].startswith("VALUE-")
  assert first[0]["key"] in first[0]["prompt"]
  assert first[0]["answer"] in first[0]["prompt"]
  assert first.to_list() == second.to_list()


def test_context_metrics_handle_normal_and_edge_cases():
  assert metrics.perplexity_from_loss(0.0) == 1.0
  assert math.isnan(metrics.perplexity_from_loss(float("nan")))
  assert metrics.perplexity_from_loss(1000.0) == float("inf")

  assert metrics.bits_per_byte_from_loss(math.log(2), token_count=10, byte_count=5) == pytest.approx(2.0)
  assert math.isnan(metrics.bits_per_byte_from_loss(1.0, token_count=0, byte_count=5))
  assert metrics.tokens_per_second(100, 4.0) == 25.0
  assert metrics.tokens_per_second(100, 0.0) == 0.0
  assert metrics.normalize_generation_text("  The\n VALUE\t ") == "the value"
  assert metrics.exact_match_score(" VALUE ", "value") == 1.0
