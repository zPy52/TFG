import pytest
import torch

from src.context import _qwen
from src.context.dct import _dct_basis
from src.context.performer import _feature_projection


class Tokenizer:
  def __init__(self, *, eos_token=None, unk_token=None):
    self.eos_token = eos_token
    self.unk_token = unk_token
    self.pad_token = None


def test_prepare_tokenizer_uses_eos_then_unk_for_padding():
  eos = Tokenizer(eos_token="<eos>", unk_token="<unk>")
  unk = Tokenizer(unk_token="<unk>")

  assert _qwen.prepare_tokenizer(eos).pad_token == "<eos>"
  assert _qwen.prepare_tokenizer(unk).pad_token == "<unk>"


def test_repeat_kv_repeats_key_value_heads_without_copy_when_unneeded():
  states = torch.arange(1 * 2 * 3 * 4).reshape(1, 2, 3, 4)

  repeated = _qwen.repeat_kv(states, 3)

  assert _qwen.repeat_kv(states, 1) is states
  assert repeated.shape == (1, 6, 3, 4)
  assert torch.equal(repeated[:, 0], states[:, 0])
  assert torch.equal(repeated[:, 1], states[:, 0])
  assert torch.equal(repeated[:, 3], states[:, 1])


def test_rotary_helpers_preserve_shape_and_rotate_halves():
  x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
  query = torch.ones(1, 2, 3, 4)
  key = torch.ones(1, 2, 3, 4)
  cos = torch.ones(1, 3, 4)
  sin = torch.zeros(1, 3, 4)

  assert torch.equal(_qwen.rotate_half(x), torch.tensor([[[[-3.0, -4.0, 1.0, 2.0]]]]))
  rotated_query, rotated_key = _qwen.apply_rotary_pos_emb(query, key, cos, sin)
  assert rotated_query.shape == query.shape
  assert rotated_key.shape == key.shape
  assert torch.equal(rotated_query, query)


class FakeAttention(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.head_dim = 2
    self.num_key_value_groups = 1
    self.scaling = 1.0
    self.q_proj = torch.nn.Linear(4, 4, bias=False)
    self.k_proj = torch.nn.Linear(4, 4, bias=False)
    self.v_proj = torch.nn.Linear(4, 4, bias=False)
    self.o_proj = torch.nn.Linear(4, 4, bias=False)

  def forward(self, hidden_states):
    return hidden_states


def test_project_dense_and_finalize_attention_shapes():
  module = FakeAttention()
  hidden_states = torch.randn(2, 3, 4)

  input_shape, query, key, value = _qwen.project_qkv(module, hidden_states)
  dense_output, dense_weights = _qwen.dense_attention(module, query, key, value, attention_mask=None)
  final = _qwen.finalize_attention_output(module, dense_output, input_shape)

  assert input_shape == (2, 3)
  assert query.shape == (2, 2, 3, 2)
  assert key.shape == (2, 2, 3, 2)
  assert value.shape == (2, 2, 3, 2)
  assert dense_output.shape == (2, 2, 3, 2)
  assert dense_weights.shape == (2, 2, 3, 3)
  assert final.shape == hidden_states.shape


def test_patch_attention_modules_patches_fake_attention_and_errors_when_absent():
  model = torch.nn.Sequential(FakeAttention())

  patched = _qwen.patch_attention_modules(
    model,
    patch_name="test_patch",
    forward_builder=lambda module: lambda self, hidden_states: (hidden_states + 1, None),
  )

  assert patched == 1
  assert model[0]._long_context_patch_name == "test_patch"
  output, weights = model[0](torch.zeros(1, 1, 4))
  assert weights is None
  assert torch.equal(output, torch.ones(1, 1, 4))

  with pytest.raises(RuntimeError, match="No compatible"):
    _qwen.patch_attention_modules(
      torch.nn.Sequential(torch.nn.Linear(2, 2)),
      patch_name="none",
      forward_builder=lambda module: module.forward,
    )


class ChatTokenizer:
  chat_template = "template"

  def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
    assert tokenize is False
    assert add_generation_prompt is True
    return f"templated:{enable_thinking}:{messages[0]['content']}"


def test_build_needle_prompt_text_uses_chat_template_or_fallback():
  assert _qwen.build_needle_prompt_text(ChatTokenizer(), "Question?", True) == "templated:True:Question?"
  fallback = _qwen.build_needle_prompt_text(object(), "Question?", False)
  assert fallback.startswith("Answer with only the value.")
  assert "Question?" in fallback


def test_extract_short_answer_handles_think_blocks_punctuation_and_empty_text():
  assert _qwen.extract_short_answer("<think>hidden</think> VALUE-123, more") == "VALUE-123"
  assert _qwen.extract_short_answer("  (answer); next") == "answer"
  assert _qwen.extract_short_answer("   ") == ""


def test_dct_basis_has_expected_shape_dtype_and_orthonormal_columns():
  basis = _dct_basis(seq_len=8, rank=4, device=torch.device("cpu"), dtype=torch.float64)

  assert basis.shape == (8, 4)
  assert basis.dtype == torch.float64
  gram = basis.T @ basis
  assert torch.allclose(gram, torch.eye(4, dtype=torch.float64), atol=1e-6)


def test_performer_feature_projection_reuses_and_redraws_registered_buffer():
  module = torch.nn.Module()
  module.head_dim = 2

  first = _feature_projection(module, feature_dim=3, redraw_interval=2, device=torch.device("cpu"))
  second = _feature_projection(module, feature_dim=3, redraw_interval=2, device=torch.device("cpu"))
  before_redraw = second.clone()
  third = _feature_projection(module, feature_dim=3, redraw_interval=2, device=torch.device("cpu"))
  resized = _feature_projection(module, feature_dim=4, redraw_interval=2, device=torch.device("cpu"))

  assert first.shape == (2, 3)
  assert second.data_ptr() == first.data_ptr()
  assert third.data_ptr() == first.data_ptr()
  assert not torch.equal(before_redraw, third)
  assert resized.shape == (2, 4)
