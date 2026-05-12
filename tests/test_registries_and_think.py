import pytest
from types import SimpleNamespace

from src.context import registry as context_registry
from src.think import data as think_data
from src.think import eval as think_eval
from src.think import metrics as think_metrics
from src.think import registry as think_registry


def test_context_registry_lists_all_variants_and_modes():
  specs = context_registry.list_context_variants()

  assert len(specs) == 10
  assert {(spec.name, spec.thinking_enabled) for spec in specs} == {
    (name, enabled)
    for name in ("vanilla", "sliding_window", "performer", "transformer_xl", "dct")
    for enabled in (False, True)
  }


def test_context_registry_resolves_colon_mode_and_rejects_bad_inputs():
  enabled = context_registry.get_context_variant("performer:enabled")

  assert enabled.name == "performer"
  assert enabled.thinking_enabled is True
  assert enabled.base_model_id == "Qwen/Qwen3-1.7B"
  assert enabled.max_eval_lengths == (4096, 8192, 16384)

  with pytest.raises(ValueError):
    context_registry.resolve_context_variant("vanilla", "sometimes")
  with pytest.raises(KeyError):
    context_registry.get_context_variant("unknown")


def test_think_registry_lists_models_and_mode_specific_generation_defaults():
  specs = think_registry.list_think_models()
  disabled = think_registry.resolve_think_model("qwen3_0_6b", "disabled")
  enabled = think_registry.resolve_think_model("qwen3_0_6b", "enabled")

  assert len(specs) == 4
  assert disabled.model_id == "Qwen/Qwen3-0.6B"
  assert disabled.default_max_new_tokens == 256
  assert enabled.default_max_new_tokens == 1024
  assert enabled.default_temperature == 0.6

  with pytest.raises(ValueError):
    think_registry.resolve_think_model("qwen3_0_6b", "maybe")
  with pytest.raises(KeyError):
    think_registry.get_think_model("qwen3_9b")


def test_gsm8k_data_helpers_format_prompts_limit_dataset_and_extract_gold():
  dataset = think_data.Dataset.from_list([{"x": 1}, {"x": 2}, {"x": 3}])

  assert len(think_data._limit_dataset(dataset, -1)) == 3
  assert len(think_data._limit_dataset(dataset, 0)) == 0
  assert len(think_data._limit_dataset(dataset, 2)) == 2

  messages = think_data.format_gsm8k_messages("  What is 2+2?  ", "disabled")
  assert messages[0]["role"] == "system"
  assert "\\boxed{}" in messages[0]["content"]
  assert messages[1] == {"role": "user", "content": "What is 2+2?"}
  assert think_data.extract_gsm8k_gold("reasoning\n#### 42") == "42"

  with pytest.raises(ValueError):
    think_data.format_gsm8k_messages("question", "unknown")


def test_gsm8k_sft_targets_are_mode_specific_and_use_chat_template():
  answer = "There are 40 apples.\nThen 2 more arrive.\n#### 42"

  assert think_data.format_gsm8k_sft_target(answer, "disabled") == "\\boxed{42}"
  assert (
    think_data.format_gsm8k_sft_target(answer, "enabled")
    == "<think>There are 40 apples.\nThen 2 more arrive.</think>\n\\boxed{42}"
  )

  class ChatTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
      del tokenize
      del add_generation_prompt
      assert messages[0]["content"] == think_data.PROMPT_TEMPLATES["enabled"]
      assert messages[1] == {"role": "user", "content": "What is 40+2?"}
      assert messages[2]["role"] == "assistant"
      return f"assistant::{messages[2]['content']}"

  text = think_data.format_gsm8k_sft_text(
    ChatTokenizer(),
    question=" What is 40+2? ",
    answer=answer,
    thinking_mode="enabled",
  )

  assert text.endswith("\\boxed{42}")
  assert text.startswith("assistant::<think>")


def test_think_metrics_extract_and_normalize_answers():
  assert think_metrics.strip_think_block("<think>hidden</think> \\boxed{42}") == "\\boxed{42}"
  assert think_metrics.extract_prediction_answer("Final answer: 1,234.") == "1,234"
  assert think_metrics.extract_prediction_answer("work #### 56") == "56"
  assert think_metrics.extract_prediction_answer("numbers 3 then 9") == "9"
  assert think_metrics.exact_match_score("001.2300", "1.23") == 1.0
  assert think_metrics.exact_match_score("2/4", "1/2") == 1.0
  assert think_metrics.boxed_format_score("<think>x</think> \\boxed{7}") == 1.0


class FakeReasoningTokenizer:
  def encode(self, text, add_special_tokens=False):
    del add_special_tokens
    return [8, 9] if text == "</think>" else [ord(char) for char in text]


def test_think_token_counters_support_tensors_and_subsequence_reasoning():
  assert think_metrics.count_completion_tokens([1, 2, 3]) == 3
  assert think_metrics.count_reasoning_tokens(FakeReasoningTokenizer(), [1, 8, 9, 2]) == 3
  assert think_metrics.count_reasoning_tokens(FakeReasoningTokenizer(), [1, 2, 3]) == 0
  assert think_metrics.tokens_per_second(10, 2.0) == 5.0
  assert think_metrics.tokens_per_second(10, 0.0) == 0.0


def test_think_eval_helpers_parse_versions_paths_specs_prompts_and_records():
  assert think_eval._parse_version_tuple("4.51.0.dev0") == (4, 51, 0)
  assert think_eval._default_metadata_path("all", "2026-04-15") == "checkpoints/metadata/think-2026-04-15.jsonl"
  assert len(think_eval._resolve_requested_specs("all", "both")) == 4
  assert len(think_eval._resolve_requested_specs("qwen3_0_6b", "both")) == 2

  spec = think_registry.resolve_think_model("qwen3_0_6b", "enabled")
  config = think_data.Gsm8kConfig(max_eval_samples=4)
  record = think_eval._build_progress_record(
    spec=spec,
    config=config,
    processed_samples=4,
    total_exact=2.0,
    total_boxed=3.0,
    total_completion_tokens=20,
    total_reasoning_tokens=8,
    elapsed_seconds=2.0,
  )

  assert record["exact_match"] == 0.5
  assert record["boxed_format_rate"] == 0.75
  assert record["mean_completion_tokens"] == 5.0
  assert record["mean_reasoning_tokens"] == 2.0
  assert record["tokens_per_second"] == 10.0


def test_think_eval_prompt_builder_uses_chat_template_or_plain_text():
  class ChatTokenizer:
    chat_template = "template"

    def apply_chat_template(
      self,
      messages,
      tokenize=False,
      add_generation_prompt=True,
      enable_thinking=False,
    ):
      del tokenize
      del add_generation_prompt
      return f"{enable_thinking}::{messages[0]['content']}::{messages[1]['content']}"

  templated = think_eval._build_prompt_text(
    ChatTokenizer(),
    question="Q?",
    thinking_mode="enabled",
    enable_thinking=True,
  )
  fallback = think_eval._build_prompt_text(
    object(),
    question="Q?",
    thinking_mode="disabled",
    enable_thinking=False,
  )

  assert templated.startswith("True::")
  assert "Q?" in templated
  assert "Return only the final answer" in fallback
  assert fallback.endswith("Q?")


def test_think_eval_bundle_loads_lora_adapter(monkeypatch):
  spec = think_registry.resolve_think_model("qwen3_0_6b", "disabled")
  base_bundle = SimpleNamespace(model=object(), tokenizer=object())

  monkeypatch.setattr(
    think_eval,
    "build_think_model",
    lambda received_spec, load_in_4bit: base_bundle,
  )

  def fake_load_lora_adapter(model, adapter_path, *, is_trainable=False):
    assert model is base_bundle.model
    assert adapter_path == "checkpoints/think/qwen3_0_6b-disabled-run"
    assert is_trainable is False
    return "adapter-model"

  monkeypatch.setattr(think_eval, "load_lora_adapter", fake_load_lora_adapter)

  bundle = think_eval._build_eval_bundle(
    spec,
    load_in_4bit=True,
    load_from="checkpoints/think/qwen3_0_6b-disabled-run",
  )

  assert bundle is base_bundle
  assert bundle.model == "adapter-model"
