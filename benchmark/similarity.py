"""How similar the pictures of benchmark.py's `quality` and `cfg1` groups are to normal ComfyUI's and to 1660BOLT+'s.

    python similarity.py results.json FOLDER_WITH_THE_PICTURES          writes data/similarity.json

SSIM as scikit-image computes it by default: 7x7 windows on the 8-bit RGB pictures. 1 means identical.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

rows = {r["name"]: r for r in json.load(open(sys.argv[1])) if r["name"].startswith("quality_")}
pictures = {}
for name, row in rows.items():
    _, scene, config = name.split("_", 2)
    pictures.setdefault(scene, {})[config] = np.asarray(Image.open(os.path.join(sys.argv[2], row["file"])).convert("RGB"))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "similarity.json")
result = json.load(open(path)) if os.path.exists(path) else {}
for scene, p in pictures.items():
    ssim = lambda a, b: round(float(structural_similarity(p[a], p[b], channel_axis=2)), 3)
    result[scene] = {"to_normal": {c: ssim("normal", c) for c in ("nudge", "full", "ls", "ls_fast", "cfg1") if c in p},
                     "to_full": {c: ssim("full", c) for c in ("ls", "ls_fast", "cfg1") if c in p}}
    print(scene, result[scene])
json.dump(result, open(path, "w"), indent=1)
