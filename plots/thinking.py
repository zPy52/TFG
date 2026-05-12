#!/usr/bin/env python3
"""Render the thinking vs. non-thinking GSM8K grid used in the TFG."""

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
DEFAULT_OUTPUT = ROOT / "plots" / "thinking.png"

LONG_EVAL_PATH = METADATA_DIR / "think-2026-04-15T20-31-53.jsonl"
TRAINED_METADATA_GLOB = "think-train-*.jsonl"

SERIES_ORDER = [
  ("qwen3_0_6b", "disabled", "0.6B (think off)"),
  ("qwen3_0_6b", "enabled", "0.6B (think on)"),
  ("qwen3_1_7b", "disabled", "1.7B (think off)"),
  ("qwen3_1_7b", "enabled", "1.7B (think on)"),
]

INK = "#202124"
MUTED = "#555555"
LIGHT_TEXT = "#4b4b4b"
TITLE_SIZE = 28
SUBTITLE_SIZE = 19
AXIS_LABEL_SIZE = 22
TICK_LABEL_SIZE = 18
VALUE_LABEL_SIZE = 16
LEGEND_SIZE = 24
BROWN_DARK = "#7A4F22"
BROWN_LIGHT = "#C9A87A"
TEAL_DARK = "#2F5D7C"
TEAL_LIGHT = "#7BA7C2"
SERIES_STYLES = {
  "0.6B (think off)": {"color": TEAL_LIGHT, "linestyle": (0, (5, 3))},
  "0.6B (think on)": {"color": TEAL_DARK, "linestyle": "solid"},
  "1.7B (think off)": {"color": BROWN_LIGHT, "linestyle": (0, (5, 3))},
  "1.7B (think on)": {"color": BROWN_DARK, "linestyle": "solid"},
}


def load_jsonl(path: Path) -> list[dict]:
  records = []
  with path.open("r", encoding="utf-8") as file:
    for line in file:
      line = line.strip()
      if line:
        records.append(json.loads(line))
  return records


def default_metadata_path() -> Path:
  trained_runs = sorted(
    METADATA_DIR.glob(TRAINED_METADATA_GLOB),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
  )
  if trained_runs:
    return trained_runs[0]
  return LONG_EVAL_PATH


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


def compact_decimal(value: float) -> str:
  if abs(value) >= 1000:
    return f"{value / 1000:.1f}k"
  if abs(value) >= 100:
    return f"{value:.0f}"
  if abs(value) >= 10:
    return f"{value:.1f}"
  return f"{value:.2f}".rstrip("0").rstrip(".")


def eval_series(records: list[dict], y_key: str, percent: bool = False) -> list[tuple[float, float]]:
  points = []
  for record in records:
    if record.get("phase") != "eval":
      continue
    x = number(record, "samples")
    y = number(record, y_key)
    if x is None or y is None:
      continue
    if percent:
      y *= 100
    points.append((x, y))
  return sorted(points)


def long_eval_groups(records: list[dict]) -> list[dict]:
  groups = []
  for model, mode, label in SERIES_ORDER:
    selected = [
      record
      for record in records
      if record.get("model") == model and record.get("thinking_mode") == mode
    ]
    groups.append({"label": label, "records": selected})
  return groups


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


def title_cell(ax, title: str, subtitle: str, title_width: int = 38, subtitle_width: int = 52) -> None:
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


def draw_line_panel(
  ax,
  groups: list[dict],
  y_key: str,
  ylabel: str,
  percent: bool = False,
  ylim: tuple[float, float] | None = None,
  xlim: tuple[float, float] = (10, 1319),
  xticks: list[float] | None = None,
) -> None:
  for group in groups:
    points = eval_series(group["records"], y_key, percent=percent)
    x = [point[0] for point in points]
    y = [point[1] for point in points]
    style = SERIES_STYLES[group["label"]]
    ax.plot(
      x,
      y,
      label=group["label"],
      color=style["color"],
      linestyle=style["linestyle"],
      linewidth=3.0,
      solid_capstyle="round",
    )

  ax.set_xlabel("Problemas evaluados", color=MUTED, labelpad=13, fontsize=AXIS_LABEL_SIZE)
  ax.set_ylabel(ylabel, color=MUTED, labelpad=12, fontsize=AXIS_LABEL_SIZE)
  ax.set_xlim(*xlim)
  ax.set_xticks(xticks or [10, 330, 660, 990, 1319])
  if ylim is not None:
    ax.set_ylim(*ylim)
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: compact_decimal(value)))


def final_values(groups: list[dict], y_key: str, percent: bool = False) -> list[tuple[str, float]]:
  values = []
  for group in groups:
    points = eval_series(group["records"], y_key, percent=percent)
    if points:
      values.append((group["label"], points[-1][1]))
  return values


def draw_bar_panel(
  ax,
  values: list[tuple[str, float]],
  ylabel: str,
  suffix: str = "",
  ylim: tuple[float, float] | None = None,
) -> None:
  labels = [label for label, _ in values]
  y = [value for _, value in values]
  x = np.arange(len(values), dtype=float)
  colors = [SERIES_STYLES[label]["color"] if label in SERIES_STYLES else "#b5b5b5" for label in labels]

  ax.bar(x, y, color=colors, edgecolor=colors, width=0.66)
  ax.set_xticks(x)
  ax.set_xticklabels(labels, rotation=22, ha="right")
  ax.set_ylabel(ylabel, color=MUTED, labelpad=8, fontsize=AXIS_LABEL_SIZE)
  ax.set_xlim(-0.55, len(values) - 0.45)
  if ylim is not None:
    ax.set_ylim(*ylim)
  else:
    top = max(y) if y else 1
    ax.set_ylim(0, top * 1.18 if top > 0 else 1)
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: compact_decimal(value)))

  top = max(y) if y else 1
  offset = top * 0.02 if top > 0 else 0.02
  for xpos, value in zip(x, y):
    ax.text(
      xpos,
      value + offset,
      f"{compact_decimal(value)}{suffix}",
      ha="center",
      va="bottom",
      fontsize=VALUE_LABEL_SIZE,
      color=INK,
      clip_on=False,
    )


def render(output: Path, metadata_path: Path | None = None) -> Path:
  plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
  })

  selected_metadata_path = metadata_path or default_metadata_path()
  long_groups = long_eval_groups(load_jsonl(selected_metadata_path))

  fig, axes = plt.subplots(3, 2, figsize=(18, 22), dpi=180)
  fig.patch.set_facecolor("white")

  panels = [
    (
      axes[0, 0],
      "Respeto por el formato final",
      "Porcentaje final de respuestas que respetan el formato de salida \\boxed{}",
      lambda ax: draw_bar_panel(
        ax,
        final_values(long_groups, "boxed_format_rate", True),
        "Formato correcto (%)",
        "%",
        (0, 100),
      ),
    ),
    (
      axes[0, 1],
      "Accuracy final tras entrenar",
      "Evaluación sobre el split test completo de GSM8K (1 319 problemas)",
      lambda ax: draw_bar_panel(
        ax,
        final_values(long_groups, "exact_match", True),
        "Exact match (%)",
        "%",
        (0, 100),
      ),
    ),
    (
      axes[1, 0],
      "Accuracy (exact match)",
      "Evaluación acumulada sobre el split test de GSM8K (1 319 problemas)",
      lambda ax: draw_line_panel(ax, long_groups, "exact_match", "Exact match (%)", True, (0, 100)),
    ),
    (
      axes[1, 1],
      "Media acumulada de tokens generados por problema",
      "Promedio acumulado de tokens de respuesta hasta cada punto de la evaluación",
      lambda ax: draw_line_panel(
        ax,
        long_groups,
        "mean_completion_tokens",
        "Tokens medios",
        False,
        (0, 1050),
      ),
    ),
    (
      axes[2, 0],
      "Media acumulada de tokens de razonamiento por problema",
      "Promedio acumulado de tokens de razonamiento hasta cada punto de la evaluación",
      lambda ax: draw_line_panel(
        ax,
        long_groups,
        "mean_reasoning_tokens",
        "Tokens medios",
        False,
        (0, 500),
      ),
    ),
  ]

  for ax, title, subtitle, draw in panels:
    apply_axis_style(ax)
    title_cell(ax, title, subtitle)
    draw(ax)

  axes[2, 1].set_visible(False)

  handles, labels = axes[0, 0].get_legend_handles_labels()
  if not handles:
    handles, labels = axes[1, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=3,
    handletextpad=0.8,
    columnspacing=2.4,
    bbox_to_anchor=(0.5, -0.04),
  )

  fig.subplots_adjust(
    left=0.08,
    right=0.985,
    top=0.93,
    bottom=0.10,
    wspace=0.32,
    hspace=1.05,
  )

  output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output, bbox_inches="tight", pad_inches=0.25)
  plt.close(fig)
  return output


def main() -> int:
  parser = argparse.ArgumentParser(description="Render thinking vs. non-thinking eval grid")
  parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path")
  parser.add_argument("--metadata", type=Path, default=None, help="Metadata JSONL to plot")
  args = parser.parse_args()

  output = render(args.output.resolve(), args.metadata.resolve() if args.metadata else None)
  print(f"Saved: {output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
