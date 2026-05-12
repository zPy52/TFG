#!/usr/bin/env python3
"""Render the long-context method comparison grid used in the TFG."""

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
DEFAULT_OUTPUT = ROOT / "plots" / "long_context.png"

RUNS = [
  {
    "label": "DCT",
    "path": METADATA_DIR / "dct-2026-04-27T22-30-32.jsonl",
  },
  {
    "label": "Performer",
    "path": METADATA_DIR / "performer-2026-04-25T20-56-14.jsonl",
  },
  {
    "label": "Sliding window",
    "path": METADATA_DIR / "sliding_window-2026-04-25T18-41-32.jsonl",
  },
  {
    "label": "Transformer-XL",
    "path": METADATA_DIR / "transformer_xl-2026-04-25T23-26-40.jsonl",
  },
  {
    "label": "Vanilla",
    "path": METADATA_DIR / "vanilla-2026-04-25T18-03-23.jsonl",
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
LEGEND_SIZE = 24
LINES = ["#7A4F22", "#2F5D7C", "#7A2E2E", "#3E6B3E", "#5B4A6B"]
DASHES = ["solid", "solid", "solid", "solid", "solid"]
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


def compact_decimal(value: float) -> str:
  if abs(value) >= 10_000:
    return f"{value / 1000:.0f}k"
  if abs(value) >= 1000:
    return f"{value / 1000:.1f}k"
  if abs(value) >= 100:
    return f"{value:.0f}"
  if abs(value) >= 10:
    return f"{value:.1f}"
  return f"{value:.2f}".rstrip("0").rstrip(".")


def train_records(records: list[dict]) -> list[dict]:
  return [
    record
    for record in records
    if record.get("phase") == "train" and number(record, "global_step") is not None
  ]


def validation_records(records: list[dict]) -> list[dict]:
  return [
    record
    for record in records
    if record.get("phase") == "validation" and number(record, "seq_len") is not None
  ]


def validation_lengths(groups: list[dict]) -> list[int]:
  lengths = {
    int(seq_len)
    for group in groups
    for record in validation_records(group["records"])
    for seq_len in [number(record, "seq_len")]
    if seq_len is not None
  }
  return sorted(lengths)


def validation_metric_points(records: list[dict], key: str) -> list[tuple[int, float]]:
  by_length: dict[int, float] = {}
  for record in validation_records(records):
    seq_len = number(record, "seq_len")
    value = number(record, key)
    if seq_len is not None and value is not None:
      by_length[int(seq_len)] = value
  return sorted(by_length.items())


def max_validation_metric(records: list[dict], key: str) -> float:
  values = [value for _, value in validation_metric_points(records, key)]
  if not values:
    return 0
  return max(values)


def train_points(records: list[dict]) -> list[tuple[float, float]]:
  points = []
  for record in train_records(records):
    x = number(record, "global_step")
    y = number(record, "train_loss")
    if x is not None and y is not None and x <= 60:
      points.append((x, y))
  return sorted(points)


def mean_metric(records: list[dict], key: str) -> float:
  values = [number(record, key) for record in train_records(records)]
  clean = [value for value in values if value is not None]
  if not clean:
    return 0
  return float(np.mean(clean))


def max_metric(records: list[dict], key: str) -> float:
  values = [number(record, key) for record in train_records(records)]
  clean = [value for value in values if value is not None]
  if not clean:
    return 0
  return max(clean)


def final_train_loss(records: list[dict]) -> float:
  points = train_points(records)
  if not points:
    return 0
  return points[-1][1]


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


def draw_train_loss(ax, groups: list[dict]) -> None:
  for index, group in enumerate(groups):
    points = train_points(group["records"])
    x = [point[0] for point in points]
    y = [point[1] for point in points]
    ax.plot(
      x,
      y,
      label=group["label"],
      color=LINES[index],
      linestyle=DASHES[index],
      linewidth=3.0,
      solid_capstyle="round",
    )

  ax.set_xlim(5, 60)
  ax.set_xticks([5, 20, 35, 50, 60])
  ax.set_ylim(0, 16)
  ax.set_yticks([0, 4, 8, 12, 16])
  ax.set_xlabel("Paso de entrenamiento", color=MUTED, labelpad=13, fontsize=AXIS_LABEL_SIZE)
  ax.set_ylabel("Train loss", color=MUTED, labelpad=12, fontsize=AXIS_LABEL_SIZE)


def draw_validation_lines(
  ax,
  groups: list[dict],
  key: str,
  ylabel: str,
  *,
  percent: bool = False,
  log_scale: bool = False,
) -> None:
  lengths = validation_lengths(groups)
  for index, group in enumerate(groups):
    points = validation_metric_points(group["records"], key)
    if percent:
      points = [(seq_len, value * 100) for seq_len, value in points]
    x = [seq_len for seq_len, _ in points]
    y = [value for _, value in points]
    ax.plot(
      x,
      y,
      label=group["label"],
      color=LINES[index],
      linestyle=DASHES[index],
      marker="o",
      markersize=8.5,
      linewidth=3.0,
      solid_capstyle="round",
    )
    label_offset = [12, -22, 12, 12, 12][index]
    for xpos, value in points:
      if percent and value == 0:
        continue
      label = f"{compact_decimal(value)}%" if percent else compact_decimal(value)
      point_offset = label_offset
      if log_scale and value < 10 and point_offset < 0:
        point_offset = 12
      ax.annotate(
        label,
        (xpos, value),
        xytext=(0, point_offset),
        textcoords="offset points",
        ha="center",
        va="bottom" if point_offset > 0 else "top",
        fontsize=VALUE_LABEL_SIZE,
        color=INK,
        clip_on=False,
      )

  ax.set_xlim(min(lengths) * 0.9, max(lengths) * 1.1)
  ax.set_xticks(lengths)
  ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value / 1024)}k"))
  if log_scale:
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: compact_decimal(value)))
  if percent:
    ax.set_ylim(0, 55)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
  ax.set_xlabel("Longitud evaluada", color=MUTED, labelpad=13, fontsize=AXIS_LABEL_SIZE)
  ax.set_ylabel(ylabel, color=MUTED, labelpad=12, fontsize=AXIS_LABEL_SIZE)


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

  ax.bar(x, y, color=BAR, edgecolor=BAR, width=0.66)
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

  groups = [
    {"label": run["label"], "records": load_jsonl(run["path"])}
    for run in RUNS
  ]

  fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=180)
  fig.patch.set_facecolor("white")
  """
  fig.text(
    0.035,
    0.965,
    "Métodos de contexto largo — PG-19",
    ha="left",
    va="top",
    fontsize=20,
    fontweight="semibold",
    color=INK,
  )
  fig.text(
    0.035,
    0.935,
    "Cinco variantes de atención entrenadas durante 60 pasos con secuencias de 4 096 tokens. "
    "Los agregados se recalculan desde los JSONL locales para evitar constantes stale.",
    ha="left",
    va="top",
    fontsize=10,
    color=MUTED,
  )
  """

  panels = [
    (
      axes[0, 0],
      "Perplejidad en PG-19",
      "Menor es mejor. Calculada en validación tras 64 pasos de optimizador",
      lambda ax: draw_validation_lines(
        ax,
        groups,
        "perplexity",
        "Perplejidad",
        log_scale=True,
      ),
    ),
    (
      axes[0, 1],
      "Exactitud needle-in-haystack",
      "Porcentaje de hechos insertados que el modelo recupera exactamente",
      lambda ax: draw_validation_lines(
        ax,
        groups,
        "needle_accuracy",
        "Accuracy",
        percent=True,
      ),
    ),
    (
      axes[1, 0],
      "Coste de entrenamiento",
      "Media de tokens por segundo durante el ajuste sobre PG-19",
      lambda ax: draw_bar_panel(
        ax,
        [(group["label"], mean_metric(group["records"], "tokens_per_second")) for group in groups],
        "Tokens/s",
      ),
    ),
    (
      axes[1, 1],
      "Memoria pico en evaluación",
      "Máximo registrado al medir perplejidad y needle",
      lambda ax: draw_bar_panel(
        ax,
        [(group["label"], max_validation_metric(group["records"], "peak_gpu_memory_gb")) for group in groups],
        "GB",
        " GB",
        (0, 29),
      ),
    ),
  ]

  for ax, title, subtitle, draw in panels:
    apply_axis_style(ax)
    title_cell(ax, title, subtitle)
    draw(ax)

  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=3,
    handletextpad=0.8,
    columnspacing=2.2,
    bbox_to_anchor=(0.5, 0.015),
  )

  fig.subplots_adjust(
    left=0.09,
    right=0.985,
    top=0.92,
    bottom=0.18,
    wspace=0.32,
    hspace=1.05,
  )

  output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output, bbox_inches="tight", pad_inches=0.25)
  plt.close(fig)
  return output


def main() -> int:
  parser = argparse.ArgumentParser(description="Render long-context comparison grid")
  parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path")
  args = parser.parse_args()

  output = render(args.output.resolve())
  print(f"Saved: {output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
