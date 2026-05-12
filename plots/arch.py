#!/usr/bin/env python3
"""Render the architecture training/eval-loss grid used in the TFG."""

import argparse
import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parent.parent
METADATA_DIR = ROOT / "checkpoints" / "metadata"
DEFAULT_OUTPUT = ROOT / "plots" / "arch.png"

RUNS = [
  {
    "title": "HRM",
    "path": METADATA_DIR / "hrm-2026-04-13T11-41-39.jsonl",
    "train_key": "train_loss",
    "eval_key": "val_loss",
    "x_key": "global_step",
    "train_xlim": (1, 500),
    "train_xticks": [1, 100, 200, 300, 400, 500],
    "initial_loss": 5.745,
    "eval_steps": [500, 1500, 4000, 12000, 35000, 102000, 295000, 856000, 2500000, 7200000],
  },
  {
    "title": "TRM",
    "path": METADATA_DIR / "trm-2026-04-05T21-43-40.jsonl",
    "train_key": "train_loss",
    "eval_key": "val_loss",
    "x_key": "global_step",
    "train_xlim": (1, 500),
    "train_xticks": [1, 100, 200, 300, 400, 500],
    "initial_loss": 5.753,
    "eval_steps": [500, 1500, 4000, 12000, 35000, 102000, 295000, 856000, 2500000, 7200000],
  },
  {
    "title": "Qwen3-0.6B SFT",
    "path": METADATA_DIR / "qwen-unsloth-2026-04-12T09-25-58.jsonl",
    "train_key": "loss",
    "eval_key": "eval_loss",
    "x_key": None,
    "train_xlim": (1, 500),
    "train_xticks": [1, 100, 200, 300, 400, 500],
    "initial_loss": None,
    "eval_steps": [25, 50, 75, 100, 175, 275, 450, 725, 1200, 1900],
  },
]

INK = "#202124"
MUTED = "#555555"
LIGHT_TEXT = "#4b4b4b"
TITLE_SIZE = 28
SUBTITLE_SIZE = 19
AXIS_LABEL_SIZE = 22
TICK_LABEL_SIZE = 18
VALUE_LABEL_SIZE = 16
LINE = "#7A4F22"
BAR = "#9C7A4E"


def load_jsonl(path: Path) -> list[dict]:
  records = []
  with path.open("r", encoding="utf-8") as file:
    for line in file:
      line = line.strip()
      if line:
        records.append(json.loads(line))
  return records


def number(record: dict, key: str) -> float | None:
  value = record.get(key)
  if value is None:
    return None
  try:
    out = float(value)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(out):
    return None
  return out


def compact_step(value: float) -> str:
  if value >= 1_000_000:
    return f"{value / 1_000_000:.1f}M"
  if value >= 10_000:
    return f"{value / 1000:.0f}k"
  if value >= 1000:
    return f"{value / 1000:.1f}k"
  return f"{value:.0f}"


def compact_decimal(value: float) -> str:
  if value == 0:
    return "0"
  if abs(value) < 1e-3:
    return f"{value:.2e}"
  if abs(value) < 1:
    return f"{value:.3f}"
  return f"{value:.3f}".rstrip("0").rstrip(".")


def downsample(points: list[tuple[float, float]], max_points: int) -> list[tuple[float, float]]:
  if len(points) <= max_points:
    return points
  indexes = np.unique(np.linspace(0, len(points) - 1, max_points, dtype=int))
  return [points[int(index)] for index in indexes]


def train_points(records: list[dict], run: dict) -> list[tuple[float, float]]:
  points = []
  inferred_step = 0
  for record in records:
    y = number(record, run["train_key"])
    if y is None:
      continue

    if run["x_key"] is None:
      inferred_step += 1
      x = float(inferred_step)
    else:
      x_value = number(record, run["x_key"])
      if x_value is None:
        continue
      x = x_value

    if run["train_xlim"][0] <= x <= run["train_xlim"][1]:
      points.append((x, y))

  if run["initial_loss"] is not None:
    points.insert(0, (1.0, float(run["initial_loss"])))
  return downsample(points, 160)


def closest_points(
  points: list[tuple[float, float]],
  targets: list[float],
) -> list[tuple[float, float]]:
  selected = []
  used_indexes = set()
  for target in targets:
    best_index = min(
      range(len(points)),
      key=lambda index: (abs(points[index][0] - target), index),
    )
    if best_index not in used_indexes:
      selected.append(points[best_index])
      used_indexes.add(best_index)
  return selected


def eval_points(records: list[dict], run: dict) -> list[tuple[str, float]]:
  points = []
  inferred_step = 0

  for record in records:
    if run["x_key"] is None:
      if number(record, run["train_key"]) is not None:
        inferred_step += 1
      step = float(inferred_step)
    else:
      step_value = number(record, run["x_key"])
      if step_value is None:
        continue
      step = step_value

    y = number(record, run["eval_key"])
    if y is None:
      continue
    points.append((step, y))

  selected = closest_points(points, run["eval_steps"])
  return [(compact_step(step), value) for step, value in selected]


def apply_axis_style(ax) -> None:
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color(INK)
  ax.spines["bottom"].set_color(INK)
  ax.spines["left"].set_linewidth(1.2)
  ax.spines["bottom"].set_linewidth(1.2)
  ax.tick_params(axis="both", colors=LIGHT_TEXT, labelsize=TICK_LABEL_SIZE, width=0, pad=8)
  ax.grid(False)
  ax.set_facecolor("white")


def draw_train(ax, records: list[dict], run: dict) -> None:
  points = train_points(records, run)
  x = [point[0] for point in points]
  y = [point[1] for point in points]

  ax.plot(x, y, color=LINE, linewidth=2.6, solid_capstyle="round")
  ax.set_xlim(*run["train_xlim"])
  ax.set_xticks(run["train_xticks"])
  ax.set_xlabel("Paso de entrenamiento", color=MUTED, labelpad=15, fontsize=AXIS_LABEL_SIZE)
  ax.set_ylabel("Train loss", color=MUTED, labelpad=12, fontsize=AXIS_LABEL_SIZE)

  if "Qwen" in run["title"]:
    ax.set_ylim(0, 3.4)
    ax.set_yticks([0, 0.85, 1.7, 2.55, 3.4])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
  else:
    ax.set_ylim(0, 8)
    ax.set_yticks([0, 2, 4, 6, 8])


def draw_eval(ax, records: list[dict], run: dict) -> None:
  points = eval_points(records, run)
  labels = [point[0] for point in points]
  values = [point[1] for point in points]
  x = np.arange(len(points), dtype=float)

  ax.bar(x, values, color=BAR, width=0.66, edgecolor=BAR)
  ax.set_xticks(x)
  ax.set_xticklabels(labels, rotation=35, ha="right")
  ax.set_ylabel("Eval loss", color=MUTED, labelpad=8, fontsize=AXIS_LABEL_SIZE)
  ax.set_xlim(-0.55, len(points) - 0.45)

  top = max(values) if values else 1
  tiny_values = top < 1e-3
  headroom = 1.6 if tiny_values else 1.18
  ax.set_ylim(0, top * headroom if top > 0 else 1)
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: compact_decimal(value)))

  offset = top * 0.018 if top > 0 else 0.02
  for xpos, value in zip(x, values):
    if tiny_values and value == 0:
      continue
    ax.text(
      xpos,
      value + offset,
      compact_decimal(value),
      ha="center",
      va="bottom",
      rotation=90 if tiny_values else 0,
      fontsize=VALUE_LABEL_SIZE,
      color=INK,
      clip_on=False,
    )


def title_cell(ax, title: str, subtitle: str, title_width: int = 28, subtitle_width: int = 42) -> None:
  title_lines = textwrap.wrap(title, width=title_width) or [title]
  subtitle_lines = textwrap.wrap(subtitle, width=subtitle_width) or [subtitle]
  subtitle_y = 1.06
  ax.text(
    0,
    subtitle_y,
    "\n".join(subtitle_lines),
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=SUBTITLE_SIZE,
    color=MUTED,
    linespacing=1.18,
  )
  title_y = subtitle_y + 0.085 * len(subtitle_lines) + 0.06
  ax.text(
    0,
    title_y,
    "\n".join(title_lines),
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=TITLE_SIZE,
    fontweight="semibold",
    color=INK,
    linespacing=1.05,
  )


def render(output: Path) -> Path:
  plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
  })

  records_by_run = [load_jsonl(run["path"]) for run in RUNS]
  fig, axes = plt.subplots(2, 3, figsize=(20, 14), dpi=180)
  fig.patch.set_facecolor("white")
  
  """
  fig.text(
    0.035,
    0.965,
    "Curvas de entrenamiento por arquitectura para Sudoku Extreme",
    ha="left",
    va="top",
    fontsize=20,
    fontweight="semibold",
    color=INK,
  )
  fig.text(
    0.035,
    0.935,
    "Escala lineal. Para HRM y TRM se ha registrado la pérdida cada 20 steps, mientras que Qwen3-0.6B se ha registrado en cada uno."
    "Ello hace que la gráfica de Qwen tenga más resolución, pero no afecta a las conclusiones.",
    ha="left",
    va="top",
    fontsize=10,
    color=MUTED,
  )
  """

  for col, (run, records) in enumerate(zip(RUNS, records_by_run)):
    train_ax = axes[0, col]
    eval_ax = axes[1, col]

    apply_axis_style(train_ax)
    title_cell(train_ax, run["title"], "Train loss vs. paso registrado")
    draw_train(train_ax, records, run)

    apply_axis_style(eval_ax)
    title_cell(eval_ax, run["title"], "Eval loss por checkpoint registrado")
    draw_eval(eval_ax, records, run)

  fig.subplots_adjust(
    left=0.07,
    right=0.985,
    top=0.92,
    bottom=0.10,
    wspace=0.36,
    hspace=1.05,
  )

  output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output, bbox_inches="tight", pad_inches=0.25)
  plt.close(fig)
  return output


def main() -> int:
  parser = argparse.ArgumentParser(description="Render architecture train/eval loss grid")
  parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path")
  args = parser.parse_args()

  output = render(args.output.resolve())
  print(f"Saved: {output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
