"""Draws the graphs and comparison photos from the measurements in benchmark/data.

    python benchmark/figures.py [folder with the original images]
"""
import json
import os
import re
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
INK, MUTED, GRID, QUIET = "#191919", "#666666", "#e4e4e4", "#b4b4b4"
NORMAL, BOLT, LS, FAST, CONTROL = "#f47230", "#257de0", "#c2255c", "#ee7fac", "#00b894"
VERSIONS = (("normal", "Normal ComfyUI", NORMAL), ("full", "1660BOLT+", BOLT), ("ls", "1660LS+", LS), ("ls_fast", "1660LS+ at 0.96", FAST))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True})


def data(name):
    return json.load(open(os.path.join(HERE, "data", name)))


def mean(rows, group, config):
    return statistics.mean(r["seconds"] for r in rows if r["group"] == group and r["config"] == config)


def finish(fig, ax, name, title, subtitle, legend=0, rows=1):
    """Title, subtitle and legend above the plot. Their distances are in inches, so graphs of any height look alike."""
    height = fig.get_size_inches()[1]
    top = 0.82 + (0.26 * rows if legend else 0)
    for a in fig.axes:
        a.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 1 - top / height))
    fig.text(0.02, 1 - 0.28 / height, title, fontsize=14, fontweight="bold", va="center")
    fig.text(0.02, 1 - 0.58 / height, subtitle, fontsize=10, color=MUTED, va="center")
    if legend:
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 1 - 0.68 / height), ncols=legend, frameon=False, fontsize=10, handlelength=1, handleheight=1)
    fig.savefig(os.path.join(OUT, name), dpi=160, facecolor="white")
    plt.close(fig)


def bars(name, title, subtitle, groups, series, xlabel, fmt, limit):
    """Horizontal bars, one group per row and one bar per series, values at the tips."""
    n = len(series)
    pitch, height = (0.21, 0.18) if n > 2 else (0.34, 0.3) if n == 2 else (0, 0.5)
    fig, ax = plt.subplots(figsize=(9, 1.95 + {1: 0.42, 2: 0.72}.get(n, 0.3 * n) * len(groups)))
    for s, (label, color, values) in enumerate(series):
        at = [g + (s - (n - 1) / 2) * pitch for g in range(len(groups))]
        ax.barh(at, values, height=height, color=color, label=label)
        for y, v in zip(at, values):
            ax.text(v + limit * 0.008, y, fmt.format(v), va="center", fontsize=10.5)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    finish(fig, ax, name, title, subtitle, n if n > 1 else 0)


def stacked(name, title, subtitle, rows, parts, xlabel, limit, smallest, unit="{:.2f}"):
    """One bar per row, split into parts (label, colour, one value per row), with the total at the tip."""
    fig, ax = plt.subplots(figsize=(9, 2.0 + 0.62 * len(rows)))
    left = [0] * len(rows)
    for label, color, values in parts:
        ax.barh(range(len(rows)), values, left=left, height=0.46, color=color, label=label, edgecolor="white", linewidth=1.5)
        for y, v in enumerate(values):
            if v > smallest:
                ax.text(left[y] + v / 2, y, unit.format(v), ha="center", va="center", color="white" if color in (BOLT, LS) else INK, fontsize=10.5)
        left = [a + b for a, b in zip(left, values)]
    for y, total in enumerate(left):
        ax.text(total + limit * 0.008, y, f"{total:.1f} s" if limit < 20 else f"{total:.0f} s", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    finish(fig, ax, name, title, subtitle, len(parts))


def speed_graphs():
    old, new, level, length = data("results_v1.2.json"), data("results.json"), data("model_level.json"), data("length.json")
    settings = "GTX 1660 Ti, Jib Mix Moss V4, 832×1248, 10 steps, CFG 1.4"
    new_prompt = {"normal": mean(old, "quality", "normal"), "full": mean(old, "quality", "full"), "ls": mean(new, "quality", "ls")}
    bars("speed.png", "Time for one image", settings + ". Averages, lower is better", ["Same prompt again", "New prompt"],
         [(label, color, [mean(new, "headline", c), new_prompt[c]]) for c, label, color in VERSIONS[:3]], "seconds", "{:.0f} s", 225)

    names = [("normal", "Normal ComfyUI"), ("int8_kernel", "+ INT8 matrix kernel"), ("fast_activation", "+ fast activation"), ("fast_attention", "+ fast attention"), ("int8_attention", "+ all-INT8 attention"), ("full", "+ merged layers")]
    bars("ablation.png", "What each kernel adds", "4-step test images with 1660BOLT+, average of two runs each, every row includes the ones above it",
         [n for _, n in names], [("", BOLT, [mean(old, "ablation", c) for c, _ in names])], "seconds", "{:.1f} s", 72)

    core, parts = ("gemm", "store_values", "quantize_probabilities", "bolt_attend8"), {}
    for config, kernels in level["kernels"].items():
        copy = sum(v for k, v in kernels.items() if k.startswith("Memcpy"))
        main = sum(v for k, v in kernels.items() if any(c in k for c in core))
        parts[config] = [main / 1000, (sum(kernels.values()) - main - copy) / 1000, copy / 1000]
    labels = (("Matrix multiplies and attention", BOLT), ("Small steps in between", NORMAL), ("Copying weights to the card", CONTROL))
    stacked("gpu_time.png", "Where the card spends its time in one model run", "GPU time of a single run, from a profile",
            ["Normal ComfyUI", "1660BOLT+"], [(label, color, [parts["normal"][i], parts["full"][i]]) for i, (label, color) in enumerate(labels)], "seconds of GPU time", 7.8, 0.35)

    # A picture is reading the prompt, its model runs, and a fixed rest that was measured on its own. Normal ComfyUI's
    # model runs are slower with most prompts than with the main test's, so its reading time comes from pairs of the
    # same picture with a new and a repeated prompt. For the nodes it is what a new prompt adds in the same session.
    rest, pairs = 1.4, {r["name"]: r["seconds"] for r in length}
    reading = {"normal": sum(pairs[f"length_{w}_normal_0"] - pairs[f"length_{w}_normal_1"] for w in (8, 16, 24, 32, 48, 64)) / 6,
               "full": new_prompt["full"] - mean(old, "headline", "full"), "ls": new_prompt["ls"] - mean(new, "headline", "ls")}
    negative = {"normal": 10, "full": 10, "ls": 2}
    per_run = {c: (new_prompt[c] - reading[c] - rest) / (10 + negative[c]) for c in negative}
    print("seconds to read a new prompt:", reading, "seconds per model run:", per_run)
    stacked("picture_time.png", "Where the time of one image goes", settings + ", with a new prompt", [label for _, label, _ in VERSIONS[:3]],
            [("Runs with the prompt", BOLT, [per_run[c] * 10 for c in negative]), ("Runs with the negative prompt", LS, [per_run[c] * negative[c] for c in negative]),
             ("Decoding and saving", QUIET, [rest] * 3), ("Reading a new prompt", CONTROL, [reading[c] for c in negative])], "seconds", 225, 2.5, "{:.0f}")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    words = sorted({int(r["name"].split("_")[1]) for r in length if r["group"] == "length"})
    for config, label, color in VERSIONS[:2]:
        repeated = [min(r["seconds"] for r in length if r["name"].startswith(f"length_{w}_{config}")) for w in words]
        ax.plot(words, repeated, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.text(words[-1] + 1.2, repeated[-1], f"{repeated[-1]:.0f} s", va="center")
    ax.set_ylim(0, None)
    ax.set_xlim(0, words[-1] + 7)
    ax.set_xticks(words)
    ax.set_xlabel("words in the prompt")
    ax.set_ylabel("seconds for 3 steps")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    finish(fig, ax, "prompt_length.png", "Prompt length hardly matters", "3-step test images with the prompt already read, lower is better", 2)


def cost_graph():
    """Seconds per image against model runs per image, with ComfyUI's kernels and with ours."""
    rows = data("results.json")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, color, points in (
            ("ComfyUI's kernels", NORMAL, ((20, "headline", "normal", "Normal ComfyUI"), (12, "no_kernels", "ls", "Fewer runs only"))),
            ("Our kernels", BOLT, ((20, "headline", "full", "1660BOLT+: faster kernels only"), (13, "headline", "ls_first", None), (12, "headline", "ls", "1660LS+: both"), (11, "headline", "ls_fast", None)))):
        x, y = [p[0] for p in points], [mean(rows, *p[1:3]) for p in points]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.4, zorder=3, label=name)
        for (runs, _, _, label), seconds in zip(points, y):
            if label:
                ax.scatter([runs], [seconds], s=140, color=LS if label.startswith("1660LS+") else color, edgecolor="white", linewidth=1.4, zorder=4)
                right = runs == 20
                ax.text(runs + (0 if right else 0.1), seconds + (11 if right else -11), f"{label}, {seconds:.0f} s", ha="right" if right else "left", va="center", fontweight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=2.5)
    ax.set_xlim(10.4, 20.6)
    ax.set_ylim(0, 185)
    ax.set_xticks([11, 12, 13, 20])
    ax.set_yticks([0, 40, 80, 120, 160], ["0", "40 s", "80 s", "120 s", "160 s"])
    ax.set_xlabel("model runs for one image of 10 steps")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    finish(fig, ax, "cost.png", "Two ways to save time, and both together", "Same prompt again, 832×1248, 10 steps, CFG 1.4", 2)


def runs_graph():
    """Which model runs are computed in each step."""
    sigmas = data("guidance.json")["pictures"][0]["sigma"]
    size = lambda s: s * min(s, 0.99) / (1 - min(s, 0.99))
    versions = (("Normal ComfyUI\nand 1660BOLT+", 10, False), ("1660LS+", 3, True), ("1660LS+ at 0.96", 2, True))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for v, (label, real, remembers) in enumerate(versions):
        y = v * 2.55
        ax.text(-3.55, y + 1, label, va="center", fontsize=10.5, fontweight="bold")
        count = 0
        for step, sigma in enumerate(sigmas):
            for lane in (0, 1):
                text, face, edge, ink = "run", BOLT if lane == 0 else LS, "none", "white"
                if lane and step == 0 and remembers:
                    text, face, edge, ink = "kept in\nmemory", "white", LS, INK
                elif lane and step >= real:
                    # the colour fades like the difference does
                    strength = min(1, size(sigma) / size(sigmas[real - 1])) * 0.55
                    text, face, edge, ink = "fading", matplotlib.colors.to_rgba(LS, strength), GRID, INK
                else:
                    count += 1
                ax.add_patch(FancyBboxPatch((step + 0.05, y + lane + 0.06), 0.9, 0.88, boxstyle="round,pad=0,rounding_size=0.1", facecolor=face, edgecolor=edge, linewidth=1.2))
                ax.text(step + 0.5, y + lane + 0.5, text, ha="center", va="center", fontsize=7.6 if "\n" in text else 8.6, color=ink)
        ax.text(10.15, y + 1, f"{count} runs", va="center", fontsize=12, fontweight="bold")
        for lane, name in enumerate(("prompt", "negative")):
            ax.text(-0.08, y + lane + 0.5, name, ha="right", va="center", fontsize=8.6, color=MUTED)
    for step, sigma in enumerate(sigmas):
        ax.text(step + 0.5, -0.55, f"step {step + 1}", ha="center", fontsize=9)
        ax.text(step + 0.5, 7.5, f"{sigma:.2f}", ha="center", va="center", fontsize=9, color=MUTED)
    ax.text(-0.08, 7.5, "noise level", ha="right", va="center", fontsize=9, color=MUTED)
    ax.set_xlim(-3.6, 11.5)
    ax.set_ylim(7.8, -0.9)
    ax.axis("off")
    finish(fig, ax, "runs.png", "Which model runs are really computed", "Each box is one of the two results the sampler needs in a step. 1660LS+ hands it all twenty, and computes twelve")


def steps_axis(ax, sigmas, first=1):
    ax.set_xticks(range(first, 11), [f"{n}\n{sigmas[n - 1]:.2f}" for n in range(first, 11)])
    ax.set_xlabel("step, and its noise level σ")


def guidance_graphs():
    result = data("guidance.json")
    pictures, steps = result["pictures"], range(1, 11)
    sigmas = pictures[0]["sigma"]
    of = lambda scene, name: [statistics.mean(v) for v in zip(*(p[name] for p in pictures if p["scene"] == scene and name in p))]
    noise = [[p["noise"][n] for p in pictures if "noise" in p] for n in range(10)]
    low, high = [min(v) for v in noise], [max(v) for v in noise]
    line = dict(linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.4)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.fill_between(steps, low, high, color=GRID, label="Rounding noise of one model run")
    for scene, color in (("library", BOLT), ("portrait", LS)):
        ax.plot(steps, of(scene, "added"), color=color, label=f"Added by the negative prompt, {scene}", **line)
        rule = [statistics.mean(p["rule"][n] for p in pictures if p["scene"] == scene) for n in range(2, 10)]
        ax.plot(steps[2:], rule, color=color, linewidth=1.6, linestyle=(0, (4, 3)), label="The fading rule, from step 3 on" if scene == "portrait" else None)
    ax.set_yscale("log")
    ax.set_ylim(0.015, 30)
    ax.set_yticks([0.02, 0.1, 0.5, 2, 10, 20], ["0.02 %", "0.1 %", "0.5 %", "2 %", "10 %", "20 %"])
    ax.minorticks_off()
    ax.set_ylabel("share of the step's output")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    steps_axis(ax, sigmas)
    finish(fig, ax, "guidance.png", "The negative prompt matters in the first steps", "What it adds to the output of each step at CFG 1.4, on a logarithmic scale. Averages of the recorded seeds", 2, 2)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    for ax, scene in zip(axes, ("portrait", "library")):
        ax.fill_between(steps[3:], low[3:], high[3:], color=GRID, label="Rounding noise of one model run")
        for name, label, color, style in (("error_kept", "Kept at full strength", NORMAL, "-"), ("error_none", "Left out", INK, (0, (2, 2))), ("error_fading", "Fading (1660LS+)", LS, "-")):
            ax.plot(steps[3:], of(scene, name)[3:], color=color, label=label, **{**line, "linestyle": style, "marker": "o" if style == "-" else "None", "zorder": 3 if style == "-" else 4})
        ax.set_title(scene.capitalize(), fontsize=11, loc="left", color=INK)
        ax.set_ylim(0, 21)
        ax.set_yticks([0, 5, 10, 15, 20], ["0", "5 %", "10 %", "15 %", "20 %"])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        steps_axis(ax, sigmas, 4)
    finish(fig, axes[0], "stand_in.png", "How wrong the output is without a real negative run", "Error of each step's output when the difference comes from step 3, in percent of the output", 4)

    fig, ax = plt.subplots(figsize=(9, 3.9))
    rows = [(n, name) for n in range(4) for name in ("uncond", "d")]
    for at, (n, name) in enumerate(rows):
        values = [v for scene in result["borrowed"].values() for v in scene[n][name]]
        y, color = at + n * 0.5, LS if name == "uncond" else BOLT
        ax.plot([min(values), max(values)], [y, y], color=color, linewidth=9, solid_capstyle="round", label={"uncond": "The negative prompt's run", "d": "The difference between both runs"}[name] if n == 0 else None)
        ax.text(max(values) * 1.13, y, f"{min(values):.0f} to {max(values):.0f} %", va="center", fontsize=10.5)
    ax.axvline(100, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(96, -0.85, "as wrong as leaving it out", ha="right", va="center", fontsize=9.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(4, 1600)
    ax.set_xticks([5, 10, 25, 50, 100, 250, 500], ["5 %", "10 %", "25 %", "50 %", "100 %", "250 %", "500 %"])
    ax.minorticks_off()
    ax.set_yticks([n * 2.5 + 0.5 for n in range(4)], [f"Step {n + 1}" for n in range(4)])
    ax.set_ylim(9.2, -1.3)
    ax.set_xlabel("error, compared with the size of the difference")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    finish(fig, ax, "first_step.png", "Only the first step can be borrowed from another seed", "How wrong a step becomes when a result of another seed is used in it, on a logarithmic scale", 2)


# where the names go in the graph of all ideas: distance from the point, and which side of the text touches it
IDEA_LABELS = {
    "All negative runs real (1660BOLT+)": ("1660BOLT+", 0, -0.0075, "center"),
    "1660LS+: step 1's negative run from memory, real in steps 2 and 3, then fading": ("1660LS+", -0.6, 0.006, "right"),
    "1660LS+ at 0.96: step 1's negative run from memory, real in step 2, then fading": ("1660LS+\nat 0.96", 0, -0.0115, "center"),
    "Real in steps 1 to 5, then fading": ("steps 1 to 5", 0.6, -0.003, "left"),
    "Real in steps 1 to 4, then fading": ("steps 1 to 4", 0.5, -0.0045, "left"),
    "Real in steps 1 to 3, then fading": ("steps 1 to 3", -0.5, 0.0035, "right"),
    "Real in step 1 only, then fading": ("step 1 only", 0.6, -0.001, "left"),
    "Real in steps 1 to 3, then left out": ("steps 1 to 3, then left out", 0.3, -0.0085, "left"),
    "Real in steps 1 to 4, then kept at full strength": ("steps 1 to 4, then full strength", 0.6, 0.0005, "left"),
    "Real in steps 1 to 3, then kept at full strength": ("steps 1 to 3, then full strength", 0.6, 0, "left"),
    "Real in steps 1, 2, 4 and 7, kept in between": ("steps 1, 2, 4 and 7, two versions", 0.6, 0, "left"),
    "Real in steps 1, 3 and 6, kept in between": ("steps 1, 3 and 6", -0.6, 0, "right"),
    "Real in steps 1, 4, 7 and 10, kept in between": ("steps 1, 4, 7 and 10", 0.6, -0.002, "left"),
    "Steps 1, 2, 4 and 7, continuing the trend in between": ("steps 1, 2, 4 and 7, following the trend", 0.6, 0.0035, "left"),
    "Half-size negative run in every step": ("half-size run in every step", 0.6, 0, "left"),
}


def ideas_graph():
    """Every tested way of saving negative runs, on the portrait."""
    ideas = data("ideas.json")
    fig, ax = plt.subplots(figsize=(9, 5.9))
    place = lambda i: (i["seconds"]["portrait"], i["to_full"]["portrait"])
    family = lambda name: sorted(place(i) for i in ideas if i["family"] == name and "portrait" in i["seconds"])
    ax.plot(*zip(*family("fading")), color=LS, linewidth=1.4, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.2, zorder=3, label="Real first steps, then fading")
    ax.plot(*zip(*family("other")), color=QUIET, linestyle="none", marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.2, zorder=2, label="Other ideas")
    ax.axhline(family("control")[0][1], color=CONTROL, linewidth=1.6, linestyle=(0, (4, 3)), zorder=1, label="1660BOLT+ with one rounding step changed")
    for i in ideas:
        x, y = place(i) if "portrait" in i["seconds"] else (0, 0)
        big = i["family"] in ("final", "full")
        if big:
            ax.scatter([x], [y], s=150, color={20: BOLT, 12: LS, 11: FAST}[i["model_runs"]], edgecolor="white", linewidth=1.2, zorder=4)
        if i["idea"] in IDEA_LABELS:
            label, dx, dy, side = IDEA_LABELS[i["idea"]]
            ax.text(x + dx, y + dy, label, fontsize=11 if big else 9, ha=side, va="center", fontweight="bold" if big else "normal", color=INK if i["family"] != "other" else MUTED,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=1.5)
    ax.set_xlim(32, 66)
    ax.set_ylim(0.85, 1.006)
    ax.set_yticks([0.85, 0.9, 0.95, 1.0])
    ax.set_xlabel("seconds per image")
    ax.set_ylabel("similarity to 1660BOLT+ (SSIM)")
    ax.grid(color=GRID, linewidth=0.8)
    finish(fig, ax, "ideas.png", "Every idea for the negative prompt that we tested", "Portrait scene. Further left is faster, further up is closer to the image with all 20 model runs", 3)


def quality_graph():
    similarity = data("similarity.json")
    scenes = sorted(similarity, key=lambda s: -similarity[s]["to_normal"]["nudge"])
    fig, ax = plt.subplots(figsize=(9, 1.95 + 0.85 * len(scenes)))
    series = (("nudge", "Normal ComfyUI, one rounding step changed", CONTROL, "D"), ("full", "1660BOLT+", BOLT, "o"), ("ls", "1660LS+", LS, "s"), ("ls_fast", "1660LS+ at 0.96", LS, "^"), ("cfg1", "1660BOLT+ at CFG 1, no negative prompt", MUTED, "X"))
    for y, scene in enumerate(scenes):
        if y % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", zorder=0)
        for lane, (config, label, color, marker) in enumerate(series):
            # every version has its own lane, so equal values don't cover each other.
            # The faster setting is a variant of 1660LS+, so it has the same colour with a hollow marker
            face, edge, width = ("white", color, 1.8) if config == "ls_fast" else (color, "white", 0.8)
            ax.scatter([similarity[scene]["to_normal"][config]], [y + (lane - 2) * 0.17], s=62, facecolor=face, edgecolor=edge, marker=marker, linewidth=width, zorder=3, label=label if y == 0 else None)
    ax.set_yticks(range(len(scenes)), [s.capitalize() for s in scenes])
    ax.set_ylim(len(scenes) - 0.5, -0.5)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("similarity to the normal ComfyUI picture (SSIM), 1 means identical")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    finish(fig, ax, "quality.png", "How much do the pictures change?", "Same seed and settings, one row per test scene", 2, 3)


# comparison photos: name of the file -> what to show. The pictures are found by the start of their names
SIDE_BY_SIDE = (("Normal ComfyUI", "normal"), ("1660BOLT+", "full"), ("1660LS+", "ls"))
PHOTOS = {
    **{f"compare_{scene}": [(label, f"quality_{scene}_{config}") for label, config in SIDE_BY_SIDE] for scene in ("portrait", "diner", "anime")},
    "compare_library": [("Normal ComfyUI", "quality_library_normal"), ("One rounding step changed", "quality_library_nudge"), ("1660BOLT+", "quality_library_full"), ("1660LS+", "quality_library_ls")],
    "no_negative": [("1660BOLT+, 20 runs", "quality_library_full"), ("1660LS+, 12 runs", "quality_library_ls"), ("No negative prompt, 10 runs", "quality_library_cfg1")],
    "failed_ideas": [("All 20 runs", "quality_portrait_full"), ("1660LS+, 12 runs", "quality_portrait_ls"), ("Kept at full strength", "idea_portrait_first3_hold"), ("Following the trend", "idea_portrait_idea5_predict")],
}


def photos(folder):
    """Side by side pictures, as new files, so that no ComfyUI metadata is carried over."""
    for name, columns in PHOTOS.items():
        w, h, gap, bar = (720, 1080, 12, 56) if len(columns) == 3 else (540, 810, 10, 46)
        font = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), bar // 2 - 2)
        sheet = Image.new("RGB", (len(columns) * (w + gap) - gap, h + bar), "white")
        for i, (label, start) in enumerate(columns):
            file = sorted(f for f in os.listdir(folder) if re.fullmatch(re.escape(start) + r"(_\d+_)?\.png", f))[-1]
            sheet.paste(Image.open(os.path.join(folder, file)).convert("RGB").resize((w, h), Image.LANCZOS), (i * (w + gap), bar))
            ImageDraw.Draw(sheet).text((i * (w + gap) + 4, bar // 5), label, INK, font)
        sheet.save(os.path.join(OUT, f"{name}.jpg"), quality=88)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    speed_graphs()
    cost_graph()
    runs_graph()
    guidance_graphs()
    ideas_graph()
    quality_graph()
    if len(sys.argv) > 1:
        photos(sys.argv[1])
