"""What the negative prompt does in each step, and how well 1660LS+ stands in for it. Reads the files of `benchmark.py record`.

    python guidance.py FOLDER          writes data/guidance.json

cond and uncond are the two pictures the model predicts in a step, d = cond - uncond. CFG adds (cfg - 1) * d = 0.4 * d to cond.
Every size below is a share of the step's whole change x - guided, in percent. That share is the same for the model's raw
output, (x - prediction) / sigma, so it can be compared with the changes per model run in the paper's other tables.
"""
import collections
import json
import os
import re
import sys

import torch

CFG = 1.4
LAST = 3  # the last step with a real negative run at the default setting


def size(sigma):
    """The rule for the size of d, as in ls_guidance.py."""
    clipped = min(sigma, 0.99)
    return sigma * clipped / (1 - clipped)


def direction(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def load(folder):
    files = collections.defaultdict(dict)
    for name in sorted(os.listdir(folder)):
        if match := re.fullmatch(r"(\w+)_(\d+)_step(\d+)\.pt", name):
            scene, seed, step = match[1], int(match[2]), int(match[3])
            s = torch.load(os.path.join(folder, name))
            s["d"] = s["cond"] - s["uncond"]
            s["change"] = (s["x"] - s["uncond"] - CFG * s["d"]).norm().item()
            files[scene, seed][step] = s
    return files


def one_picture(steps):
    row = collections.defaultdict(list)
    percent = lambda t, s: round(100 * t.norm().item() / s["change"], 3)
    for n, s in sorted(steps.items()):
        row["sigma"].append(round(s["sigma"], 4))
        row["added"].append(percent((CFG - 1) * s["d"], s))
        # direction shared with the step before: 1 is the same, 0 is unrelated
        row["direction"].append(round(direction(s["d"], steps[n - 1]["d"]), 3) if n > 1 else None)
        # error of the guided output when d comes from step LAST: shrunk by the rule, kept at its share of the output, or left out
        last = steps[LAST]
        fading, kept = size(s["sigma"]) / size(last["sigma"]), s["sigma"] / last["sigma"]
        for name, guess in (("error_fading", last["d"] * fading), ("error_kept", last["d"] * kept), ("error_none", 0 * s["d"])):
            row[name].append(percent((CFG - 1) * (guess - s["d"]), s) if n > LAST else 0)
        row["rule"].append(round(100 * (CFG - 1) * last["d"].norm().item() * fading / s["change"], 3) if n >= LAST else None)
        if "cond_again" in s:
            again = s["cond_again"] - s["uncond_again"]
            shared = max(direction(s["d"], again), 0)
            row["repeats"].append(round(shared, 3))
            row["added_repeats"].append(round(row["added"][-1] * shared ** 0.5, 3))
            row["noise"].append(round((percent(s["cond"] - s["cond_again"], s) + percent(s["uncond"] - s["uncond_again"], s)) / 2, 3))
    return row


def borrowed(pictures):
    """How wrong a step's d is, in percent of its size, when it or only its uncond comes from the same step of another seed."""
    rows = []
    for step in sorted(set.intersection(*(set(p) for p in pictures))):
        pairs = [(a[step], b[step]) for a in pictures for b in pictures if a is not b]
        error = lambda name: sorted(round(100 * ((a[name] - b[name]).norm() / a["d"].norm()).item(), 2) for a, b in pairs)
        rows.append({"step": step, "sigma": round(pairs[0][0]["sigma"], 4), "d": error("d"), "uncond": error("uncond")})
    return rows


if __name__ == "__main__":
    files = load(sys.argv[1])
    scenes = sorted({scene for scene, _ in files})
    result = {"pictures": [{"scene": scene, "seed": seed, **one_picture(steps)} for (scene, seed), steps in files.items() if len(steps) == 10],
              "borrowed": {scene: borrowed([steps for (name, _), steps in files.items() if name == scene]) for scene in scenes}}
    json.dump(result, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guidance.json"), "w"), indent=1)
    for p in result["pictures"]:
        print("\n", p["scene"], p["seed"])
        for name, values in p.items():
            if isinstance(values, list):
                print(f"  {name:14}", *(f"{v:8.3f}" if v is not None else "       -" for v in values))
    for scene, rows in result["borrowed"].items():
        print("\n borrowed,", scene)
        for r in rows:
            print(f"  step {r['step']:2}  d {r['d'][0]:7.2f} to {r['d'][-1]:7.2f}   uncond {r['uncond'][0]:7.2f} to {r['uncond'][-1]:7.2f}   ({len(r['d'])} pairs)")
