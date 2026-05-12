import subprocess
import sys

import pytest


@pytest.mark.parametrize(
  ("module", "expected"),
  [
    ("src.context.train", "Train long-context Qwen variants"),
    ("src.context.eval", "Evaluate long-context Qwen variants"),
    ("src.think.eval", "Evaluate native Qwen3 thinking"),
    ("src.think.train", "Train Qwen3 thinking vs non-thinking on GSM8K"),
  ],
)
def test_safe_module_help_commands(module, expected):
  result = subprocess.run(
    [sys.executable, "-m", module, "--help"],
    capture_output=True,
    text=True,
    timeout=20,
  )

  assert result.returncode == 0, result.stderr
  assert expected in result.stdout


@pytest.mark.parametrize(
  ("script", "expected"),
  [
    ("src/arch/qwen.py", "Train Qwen on puzzle benchmarks"),
    ("src/arch/qwen_unsloth.py", "Supervised fine-tune Qwen with Unsloth"),
    ("src/think/run_all.py", "Run the full Qwen3 thinking vs non-thinking GSM8K workflow"),
  ],
)
def test_safe_arch_script_help_commands(script, expected):
  result = subprocess.run(
    [sys.executable, script, "--help"],
    capture_output=True,
    text=True,
    timeout=20,
  )

  assert result.returncode == 0, result.stderr
  assert expected in result.stdout
