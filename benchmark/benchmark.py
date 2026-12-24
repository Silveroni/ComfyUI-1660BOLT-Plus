"""Times normal ComfyUI against 1660BOLT+ on a running ComfyUI server and writes results.json.

    python benchmark.py [headline] [ablation] [quality] [length] [order]

Needs the 1660BOLT+ node and the RES4LYF add-on for its bong_tangent scheduler, and for `quality` also nudge_node copied into custom_nodes.
Every timed image follows one with the same prompt, so the text encoder is not part of the time,
except in `quality`, where every image has a new prompt. `length` runs each prompt twice, new and repeated.
`order` checks whether normal ComfyUI's speed depends on the prompt or on what ran first after the prompt was read.
"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
OUT = os.environ.get("BENCH_OUT", "results.json")
MODEL = "Jib_Mix_Moss_V4_E_00001-int8_convrot.safetensors"
SWITCHES = ("fast_activation", "fast_attention", "int8_attention", "fused_layers")
# number of 1660BOLT+ switches that are on, None is ComfyUI without the node
CONFIGS = {"normal": None, "int8_kernel": 0, "fast_activation": 1, "fast_attention": 2, "int8_attention": 3, "full": 4}
FISHERMAN = "Portrait photo of an elderly fisherman in a wool sweater holding a rope with both hands on a harbour pier, soft evening light, detailed weathered face"
PROMPTS = {
    "portrait": "Portrait photo of a young woman with curly red hair and freckles laughing, green scarf, autumn park",
    "diner": "A red vintage car parked in front of a diner at dusk, neon sign that reads OPEN, wet asphalt with reflections",
    "library": "A modern glass library interior with spiral stairs, tall bookshelves and people reading, bright daylight",
    "anime": "Anime style illustration of a girl with long wavy blonde hair, blue eyes, massive fennec ears and a big fluffy tail, warm coat, holding an umbrella on a rainy station platform",
}


def request(path, data=None):
    data = json.dumps(data).encode() if data else None
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, data, {"Content-Type": "application/json"}), timeout=60))


def graph(config, text, seed, steps, name):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3.5_9b_w4a8_gptq.safetensors", "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, low quality, distorted", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 832, "height": 1248, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": steps, "cfg": 1.4, "sampler_name": "er_sde", "scheduler": "bong_tangent", "denoise": 1.0,
                                                    "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": name, "images": ["8", 0]}},
    }
    if config == "nudge":
        g["10"] = {"class_type": "NudgeInput", "inputs": {"model": ["1", 0]}}
    elif CONFIGS[config] is not None:
        g["10"] = {"class_type": "1660BOLT+", "inputs": {"model": ["1", 0], **{s: i < CONFIGS[config] for i, s in enumerate(SWITCHES)}}}
    if "10" in g:
        g["7"]["inputs"]["model"] = ["10", 0]
    return g


def run(group, config, text, seed, steps, name):
    prompt_id = request("/prompt", {"prompt": graph(config, text, seed, steps, name)})["prompt_id"]
    while prompt_id not in (history := request("/history/" + prompt_id)):
        time.sleep(1)
    entry = history[prompt_id]
    stamps = {m[0]: m[1].get("timestamp") for m in entry["status"]["messages"]}
    if "execution_success" not in stamps:
        raise SystemExit(f"{config} failed: {entry['status']}")
    row = {"group": group, "config": config, "seed": seed, "steps": steps, "name": name, "start": stamps["execution_start"] / 1000,
           "seconds": round((stamps["execution_success"] - stamps["execution_start"]) / 1000, 2),
           "file": [i["filename"] for o in entry["outputs"].values() for i in o.get("images", [])][0]}
    results.append(row)
    json.dump(results, open(OUT, "w"), indent=1)
    print(f"{group:9} {config:16} {name:28} {row['seconds']:7.2f} s", flush=True)


LONG = ("A wooden table by a window with a gray ceramic teapot, ripe oranges, an open book and soft morning light, "
        "a linen cloth with blue stripes, two small cups, a glass jar of honey, dried flowers in a tall vase, "
        "a wicker chair with a folded wool blanket, old floorboards, white plaster walls, a painting of the sea, "
        "a sleeping gray cat on the sill and a green garden outside behind thin curtains").split()

results = json.load(open(OUT)) if os.path.exists(OUT) else []
groups = sys.argv[1:] or ["headline", "ablation", "quality"]
if "headline" in groups:
    run("warmup", "full", FISHERMAN, 1, 3, "warmup")
    # taking turns, so a warming card cannot favour one side
    for n, config in enumerate(["normal", "full", "normal", "full", "normal", "full", "full", "full"]):
        run("headline", config, FISHERMAN, 500 + n, 10, f"headline_{n}_{config}")
if "ablation" in groups:
    run("warmup", "full", FISHERMAN, 2, 3, "warmup")
    for n, order in enumerate((list(CONFIGS), list(CONFIGS)[::-1])):
        for config in order:
            run("ablation", config, FISHERMAN, 600 + n, 4, f"ablation_{n}_{config}")
if "quality" in groups:
    # prompts change from image to image, so each one loads the text encoder again
    for config in ("normal", "full", "nudge"):
        for n, (name, text) in enumerate(PROMPTS.items()):
            run("quality", config, text, 700 + n, 10, f"quality_{name}_{config}")
if "length" in groups:
    run("warmup", "full", FISHERMAN, 3, 3, "warmup")
    for words in (8, 16, 24, 32, 48, 64):
        for n, config in enumerate(("normal", "normal", "full")):
            run("length", config, " ".join(LONG[:words]), 800 + n, 3, f"length_{words}_{config}_{n}")
if "order" in groups:
    table = " ".join(LONG[:24])
    for name, text, first in (("fisherman", FISHERMAN, "normal"), ("table", table, "full"), ("fisherman", FISHERMAN, "full"), ("table", table, "normal")):
        for n, config in enumerate((first, "normal", "normal")):
            run("order", config, text, 900 + n, 3, f"order_{name}_{first}first_{n}")
