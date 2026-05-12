from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "3"


DEFAULT_ARGS = [
  "--model",
  "all",
  "--thinking-mode",
  "both",
]


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Run the full Qwen3 thinking vs non-thinking GSM8K workflow",
    epilog=(
      "Unknown options are forwarded to `python -m src.think.train`, "
      "so smoke-test flags like `--max_train_samples 8 --max_eval_samples 4 --max_steps 1` work here too."
    ),
  )
  parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Print the train command without executing it",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  parser = _build_parser()
  args, forwarded_args = parser.parse_known_args(argv)

  repo_root = Path(__file__).resolve().parents[2]
  command = [
    sys.executable,
    "-m",
    "src.think.train",
    *DEFAULT_ARGS,
    *forwarded_args,
  ]

  print("$ " + " ".join(command), flush=True)
  if args.dry_run:
    return 0

  env = dict(os.environ)
  env["CUDA_VISIBLE_DEVICES"] = "3"
  completed = subprocess.run(command, cwd=repo_root, env=env)
  return completed.returncode


if __name__ == "__main__":
  raise SystemExit(main())
