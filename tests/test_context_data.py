from datasets import Dataset

from src.context.data import chunk_pg19_for_causal_lm


class _FakeTokenizer:
  eos_token_id = 99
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


def test_chunk_pg19_uses_progress_wrapper_when_description_is_provided(monkeypatch):
  calls: list[dict] = []

  def _fake_tqdm(iterable, total=None, desc=None, unit=None):
    calls.append(
      {
        "total": total,
        "desc": desc,
        "unit": unit,
      }
    )
    return iterable

  monkeypatch.setattr("src.context.data.tqdm", _fake_tqdm)

  dataset = Dataset.from_list(
    [
      {"text": "abcd"},
      {"text": "efgh"},
    ]
  )

  chunked = chunk_pg19_for_causal_lm(
    dataset,
    _FakeTokenizer(),
    seq_len=4,
    stride=4,
    progress_desc="Chunking PG-19 train",
  )

  assert len(chunked) > 0
  assert calls == [
    {
      "total": 2,
      "desc": "Chunking PG-19 train",
      "unit": "book",
    }
  ]
