import os

import pytest
import torch


pytestmark = pytest.mark.slow


def _require_slow_tests_enabled():
  if os.environ.get("RUN_SLOW_TESTS") != "1":
    pytest.skip("Set RUN_SLOW_TESTS=1 to run model-loading or GPU resource tests.")


def test_optional_cuda_memory_resource_check():
  _require_slow_tests_enabled()
  if not torch.cuda.is_available():
    pytest.skip("CUDA is not available in this environment.")

  torch.cuda.reset_peak_memory_stats()
  tensor = torch.zeros(1024, 1024, device="cuda")
  del tensor
  assert torch.cuda.max_memory_allocated() >= 0


def test_optional_transformers_model_loading_smoke():
  _require_slow_tests_enabled()
  transformers = pytest.importorskip("transformers")

  tokenizer = transformers.AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
  model = transformers.AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")

  assert tokenizer.eos_token_id is not None
  assert sum(parameter.numel() for parameter in model.parameters()) > 0
