"""Draws the graphs and comparison photos from the measurements in benchmark/data.

    python benchmark/figures.py [folder with the original images]
"""
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
INK, MUTED, GRID, NORMAL, BOLT, CONTROL = "#191919", "#666666", "#e4e4e4", "#f47230", "#257de0", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True})


def data(name):
    return json.load(open(os.path.join(HERE, "data", name)))


def seconds(rows, group, config):
    return [r["seconds"] for r in rows if r["group"] == group and r["config"] == config]


def finish(fig, ax, name, title, subtitle, legend=0):
    ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.86 - (0.07 if legend else 0)))
    fig.text(0.02, 0.95, title, fontsize=14, fontweight="bold", va="center")
    fig.text(0.02, 0.885, subtitle, fontsize=10, color=MUTED, va="center")
    if legend:
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.865), ncols=legend, frameon=False, fontsize=10, handlelength=1, handleheight=1)
    fig.savefig(os.path.join(OUT, name), dpi=160, facecolor="white")
    plt.close(fig)


def pairs(name, title, subtitle, groups, series, xlabel, fmt, limit):
    """Horizontal bars, one group per row and one bar per series, values at the tips."""
    fig, ax = plt.subplots(figsize=(9, 1.9 + (0.72 if len(series) > 1 else 0.42) * len(groups)))
    for s, (label, color, values) in enumerate(series):
        at = [g + (s - (len(series) - 1) / 2) * 0.34 for g in range(len(groups))]
        ax.barh(at, values, height=0.3 if len(series) > 1 else 0.5, color=color, label=label)
        for y, v in zip(at, values):
            ax.text(v + limit * 0.008, y, fmt.format(v), va="center", fontsize=10.5)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    finish(fig, ax, name, title, subtitle, len(series) if len(series) > 1 else 0)


def charts():
    rows, level, length = data("results.json"), data("model_level.json"), data("length.json")
    mean = lambda group, config: statistics.mean(seconds(rows, group, config))

    pairs("speed.png", "Time for one image", "GTX 1660 Ti, Jib Mix Moss V4, 832×1248, 10 steps, CFG 1.4. Averages, lower is better",
          ["Same prompt again", "New prompt"], [("Normal ComfyUI", NORMAL, [mean("headline", "normal"), mean("quality", "normal")]), ("1660BOLT+", BOLT, [mean("headline", "full"), mean("quality", "full")])],
          "seconds", "{:.0f} s", 225)

    names = [("normal", "Normal ComfyUI"), ("int8_kernel", "+ INT8 matrix kernel"), ("fast_activation", "+ fast activation"), ("fast_attention", "+ fast attention"), ("int8_attention", "+ all-INT8 attention"), ("full", "+ merged layers")]
    pairs("ablation.png", "What each part adds", "4-step test images, average of two runs each, every row includes the ones above it",
          [n for _, n in names], [("", BOLT, [mean("ablation", c) for c, _ in names])], "seconds", "{:.1f} s", 72)

    core = ("gemm", "store_values", "quantize_probabilities", "bolt_attend8")
    parts = {}
    for config, kernels in level["kernels"].items():
        copy = sum(v for k, v in kernels.items() if k.startswith("Memcpy"))
        main = sum(v for k, v in kernels.items() if any(c in k for c in core))
        parts[config] = [main / 1000, (sum(kernels.values()) - main - copy) / 1000, copy / 1000]
    print("seconds per model run (main, small, copy):", parts)
    fig, ax = plt.subplots(figsize=(9, 3.3))
    left = [0, 0]
    for i, (label, color) in enumerate((("Matrix multiplies and attention", BOLT), ("Small steps in between", NORMAL), ("Copying weights to the card", CONTROL))):
        values = [parts["normal"][i], parts["full"][i]]
        ax.barh([0, 1], values, left=left, height=0.42, color=color, label=label, edgecolor="white", linewidth=1.5)
        for y, v in enumerate(values):
            if v > 0.35:
                ax.text(left[y] + v / 2, y, f"{v:.2f}", ha="center", va="center", color="white" if color == BOLT else INK, fontsize=10.5)
        left = [a + b for a, b in zip(left, values)]
    for y, total in enumerate(left):
        ax.text(total + 0.06, y, f"{total:.1f} s", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks([0, 1], ["Normal ComfyUI", "1660BOLT+"])
    ax.invert_yaxis()
    ax.set_xlim(0, 7.8)
    ax.set_xlabel("seconds of GPU time")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    finish(fig, ax, "gpu_time.png", "Where the card spends its time", "One run of the model. A 10-step image at CFG 1.4 needs 20 of them", 3)

    similarity = data("similarity.json")
    pairs("quality.png", "How much does the picture change?", "Similarity to the normal ComfyUI picture (SSIM), 1.0 means identical",
          [n.capitalize() for n in similarity], [("1660BOLT+", BOLT, [v["bolt"] for v in similarity.values()]), ("Normal ComfyUI, input changed by one rounding step", CONTROL, [v["nudge"] for v in similarity.values()])],
          "SSIM", "{:.2f}", 1.08)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    words = sorted({int(r["name"].split("_")[1]) for r in length if r["group"] == "length"})
    for config, label, color in (("normal", "Normal ComfyUI", NORMAL), ("full", "1660BOLT+", BOLT)):
        repeated = [min(r["seconds"] for r in length if r["name"].startswith(f"length_{w}_{config}")) for w in words]
        ax.plot(words, repeated, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.text(words[-1] + 1.2, repeated[-1], f"{repeated[-1]:.0f} s", va="center")
        print("prompt length", label, dict(zip(words, repeated)))
    ax.set_ylim(0, None)
    ax.set_xlim(0, words[-1] + 7)
    ax.set_xticks(words)
    ax.set_xlabel("words in the prompt")
    ax.set_ylabel("seconds for 3 steps")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    finish(fig, ax, "prompt_length.png", "Prompt length hardly matters", "3-step test images with the prompt already read, lower is better", 2)


def photos(folder):
    font = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), 26)
    labels = {"normal": "Normal ComfyUI", "full": "1660BOLT+", "nudge": "Normal ComfyUI + one rounding step"}
    rows = data("results.json")
    for name, configs in (("portrait", ("normal", "full")), ("diner", ("normal", "full")), ("anime", ("normal", "full")), ("library", ("normal", "full", "nudge"))):
        w, h, bar = 720, 1080, 56
        sheet = Image.new("RGB", (w * len(configs) + 12 * (len(configs) - 1), h + bar), "white")
        for i, config in enumerate(configs):
            row = next(r for r in rows if r["name"] == f"quality_{name}_{config}")
            sheet.paste(Image.open(os.path.join(folder, row["file"])).convert("RGB").resize((w, h), Image.LANCZOS), (i * (w + 12), bar))
            text = labels[config] + ("" if config == "nudge" else f", {row['seconds']:.0f} s")
            ImageDraw.Draw(sheet).text((i * (w + 12) + 4, 12), text, INK, font)
        sheet.save(os.path.join(OUT, f"compare_{name}.jpg"), quality=90)  # a new file, so no ComfyUI metadata is carried over


os.makedirs(OUT, exist_ok=True)
charts()
if len(sys.argv) > 1:
    photos(sys.argv[1])
