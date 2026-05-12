from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "3"


# (variant, thinking_mode, extra args).
# `--bf16` keeps SDPA on the flash/mem-efficient path so vanilla full attention
# does not OOM at the long eval lengths (16384 in fp32 needs a 16 GiB scratch).
# `--max_train_chunks` caps the number of optimizer steps so each run finishes
# in a few hours rather than days. Drop the cap with `--max_train_chunks=-1`.
RUNS = [
  ("vanilla", "disabled", ["--seq_len", "4096"]),
  ("vanilla", "enabled", ["--seq_len", "4096"]),
  ("sliding_window", "disabled", ["--seq_len", "4096", "--window_size", "512"]),
  ("sliding_window", "enabled", ["--seq_len", "4096", "--window_size", "512"]),
  ("performer", "disabled", ["--seq_len", "4096", "--feature_dim", "256"]),
  ("performer", "enabled", ["--seq_len", "4096", "--feature_dim", "256"]),
  ("transformer_xl", "disabled", ["--seq_len", "4096", "--mem_len", "1024"]),
  ("transformer_xl", "enabled", ["--seq_len", "4096", "--mem_len", "1024"]),
  ("dct", "disabled", ["--seq_len", "4096", "--projection_rank", "256"]),
  ("dct", "enabled", ["--seq_len", "4096", "--projection_rank", "256"]),
]


COMMON_ARGS = [
  "--bf16",
  "--max_train_chunks", "1024",
  "--max_eval_chunks", "32",
  "--needle_samples", "16",
]


PROGRESS_PATH = Path("checkpoints/context/_progress.json")


def _format_duration(seconds: float) -> str:
  return str(timedelta(seconds=int(max(seconds, 0))))


def _print_banner(text: str) -> None:
  bar = "=" * max(len(text) + 4, 60)
  print(f"\n{bar}\n  {text}\n{bar}", flush=True)


def _write_progress(payload: dict) -> None:
  PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
  with open(PROGRESS_PATH, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=2)


def main() -> None:
  repo_root = Path(__file__).resolve().parents[2]
  env = dict(os.environ)
  env["CUDA_VISIBLE_DEVICES"] = "3"

  total_runs = len(RUNS)
  overall_started_at = time.perf_counter()
  per_run_seconds: list[float] = []
  failures: list[dict] = []

  _print_banner(
    f"Long-context sweep: {total_runs} runs, started {datetime.now():%Y-%m-%d %H:%M:%S}"
  )

  for index, (variant, thinking_mode, extra_args) in enumerate(RUNS, start=1):
    avg_seconds = (sum(per_run_seconds) / len(per_run_seconds)) if per_run_seconds else 0.0
    eta_seconds = avg_seconds * (total_runs - (index - 1))
    elapsed_seconds = time.perf_counter() - overall_started_at

    label = f"{variant} [{thinking_mode}]"
    header = (
      f"[{index}/{total_runs}] {label}  "
      f"elapsed={_format_duration(elapsed_seconds)}  "
      f"avg/run={_format_duration(avg_seconds)}  "
      f"eta={_format_duration(eta_seconds) if avg_seconds else 'unknown'}"
    )
    _print_banner(header)

    command = [
      sys.executable,
      "-m",
      "src.context.train",
      "--variant",
      variant,
      "--thinking-mode",
      thinking_mode,
      *extra_args,
      *COMMON_ARGS,
    ]
    print("$ " + " ".join(command), flush=True)

    run_started_at = time.perf_counter()
    _write_progress({
      "started_at": datetime.now().isoformat(),
      "current_run_index": index,
      "current_run_label": label,
      "completed_runs": index - 1,
      "total_runs": total_runs,
      "elapsed_seconds": elapsed_seconds,
      "average_run_seconds": avg_seconds,
      "eta_seconds": eta_seconds,
      "failures": failures,
    })

    try:
      subprocess.run(command, cwd=repo_root, env=env, check=True)
    except subprocess.CalledProcessError as exc:
      duration = time.perf_counter() - run_started_at
      failures.append({
        "label": label,
        "returncode": exc.returncode,
        "duration_seconds": duration,
      })
      print(
        f"!! {label} FAILED after {_format_duration(duration)} "
        f"(exit {exc.returncode}); continuing with the rest of the sweep.",
        flush=True,
      )
      continue

    duration = time.perf_counter() - run_started_at
    per_run_seconds.append(duration)
    print(
      f"<- {label} done in {_format_duration(duration)}",
      flush=True,
    )

  total_elapsed = time.perf_counter() - overall_started_at
  _print_banner(
    f"Sweep finished in {_format_duration(total_elapsed)}  "
    f"({len(per_run_seconds)}/{total_runs} succeeded, {len(failures)} failed)"
  )
  _write_progress({
    "finished_at": datetime.now().isoformat(),
    "completed_runs": len(per_run_seconds),
    "total_runs": total_runs,
    "elapsed_seconds": total_elapsed,
    "failures": failures,
  })

  if failures:
    sys.exit(1)


if __name__ == "__main__":
  main()
