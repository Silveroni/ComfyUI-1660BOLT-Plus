"""Times normal ComfyUI, 1660BOLT+ and 1660LS+ on a running ComfyUI server and writes results.json.

    python benchmark.py [headline] [quality] [cfg1] [settings] [ablation] [length] [order] [record]

Needs this add-on and RES4LYF, for its bong_tangent scheduler. `quality` also needs nudge_node copied into custom_nodes,
`record` needs record_node, and `settings` needs an Anima model.
Every timed image follows one with the same prompt, so the text encoder is not part of the time, except in `quality`,
where every image has another prompt than the one before it. `cfg1` makes images without a negative prompt. `length` runs
each prompt twice, new and repeated. `order` checks whether normal ComfyUI's speed depends on the prompt or on what ran
first after the prompt was read. `record` saves the model's output in every step, for guidance.py.
"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
OUT = os.environ.get("BENCH_OUT", "results.json")
PICTURES = os.environ.get("BENCH_PICTURES", "benchmark/")  # inside ComfyUI's output folder
RECORDINGS = os.path.abspath(os.environ.get("BENCH_RECORDINGS", "recordings"))
# diffusion model, text encoder and its type, VAE, empty picture
MODELS = {
    "moss": ("Jib_Mix_Moss_V4_E_00001-int8_convrot.safetensors", "qwen3.5_9b_w4a8_gptq.safetensors", "moss_image", "flux2-vae_small.safetensors", "EmptyFlux2LatentImage"),
    "anima": ("Anima_Turbo_v1-1_int8crl256.safetensors", "qwen_3_06b_base.safetensors", "stable_diffusion", "qwen_image_vae.safetensors", "EmptyLatentImage"),
}
SWITCHES = ("fast_activation", "fast_attention", "int8_attention", "fused_layers")
# number of 1660BOLT+ switches that are on, None is ComfyUI without a node
CONFIGS = {"normal": None, "int8_kernel": 0, "fast_activation": 1, "fast_attention": 2, "int8_attention": 3, "full": 4}
# 1660LS+, model runs for 10 steps: 13 as for the first image with a negative prompt, 12, 11
LS_CONFIGS = {"ls_first": {"negative_until": 0.93, "remember_first_step": False}, "ls": {"negative_until": 0.93}, "ls_fast": {"negative_until": 0.96}}
FISHERMAN = "Portrait photo of an elderly fisherman in a wool sweater holding a rope with both hands on a harbour pier, soft evening light, detailed weathered face"
PROMPTS = {
    "portrait": "Portrait photo of a young woman with curly red hair and freckles laughing, green scarf, autumn park",
    "diner": "A red vintage car parked in front of a diner at dusk, neon sign that reads OPEN, wet asphalt with reflections",
    "library": "A modern glass library interior with spiral stairs, tall bookshelves and people reading, bright daylight",
    "anime": "Anime style illustration of a girl with long wavy blonde hair, blue eyes, massive fennec ears and a big fluffy tail, warm coat, holding an umbrella on a rainy station platform",
}
ANIMA = "masterpiece, best quality, safe, 1boy, old man, lighthouse keeper with a white beard, wool sweater and yellow raincoat, holding a brass lantern with both hands, rocky coast, stormy sea, dusk"


def request(path, data=None):
    data = json.dumps(data).encode() if data else None
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, data, {"Content-Type": "application/json"}), timeout=60))


def graph(config, text, seed, steps, name, cfg=1.4, sampler="er_sde", scheduler="bong_tangent", family="moss"):
    model, clip, clip_type, vae, latent = MODELS[family]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": clip_type, "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, low quality, distorted", "clip": ["2", 0]}},
        "6": {"class_type": latent, "inputs": {"width": 832, "height": 1248, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0,
                                                    "model": ["10", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": PICTURES + name, "images": ["8", 0]}},
    }
    switches = lambda on: {"model": ["1", 0], **{s: i < on for i, s in enumerate(SWITCHES)}}
    if config == "nudge":
        g["10"] = {"class_type": "NudgeInput", "inputs": {"model": ["1", 0]}}
    elif config in ("record", "record_twice"):
        g["11"] = {"class_type": "1660BOLT+", "inputs": switches(4)}
        g["10"] = {"class_type": "RecordRuns", "inputs": {"model": ["11", 0], "files": os.path.join(RECORDINGS, name), "twice": config == "record_twice"}}
    elif config in LS_CONFIGS:
        g["10"] = {"class_type": "1660LS+", "inputs": {**switches(4), **LS_CONFIGS[config]}}
    elif CONFIGS[config] is not None:
        g["10"] = {"class_type": "1660BOLT+", "inputs": switches(CONFIGS[config])}
    else:
        g["7"]["inputs"]["model"] = ["1", 0]
    return g


def run(group, config, text, seed, steps, name, **settings):
    prompt_id = request("/prompt", {"prompt": graph(config, text, seed, steps, name, **settings)})["prompt_id"]
    while prompt_id not in (history := request("/history/" + prompt_id)):
        time.sleep(1)
    entry = history[prompt_id]
    stamps = {m[0]: m[1].get("timestamp") for m in entry["status"]["messages"]}
    if "execution_success" not in stamps:
        raise SystemExit(f"{config} failed: {entry['status']}")
    row = {"group": group, "config": config, "seed": seed, "steps": steps, "name": name, **settings, "start": stamps["execution_start"] / 1000,
           "seconds": round((stamps["execution_success"] - stamps["execution_start"]) / 1000, 2),
           "file": [i["filename"] for o in entry["outputs"].values() for i in o.get("images", [])][0]}
    results.append(row)
    json.dump(results, open(OUT, "w"), indent=1)
    print(f"{group:9} {config:16} {name:34} {row['seconds']:7.2f} s", flush=True)


LONG = ("A wooden table by a window with a gray ceramic teapot, ripe oranges, an open book and soft morning light, "
        "a linen cloth with blue stripes, two small cups, a glass jar of honey, dried flowers in a tall vase, "
        "a wicker chair with a folded wool blanket, old floorboards, white plaster walls, a painting of the sea, "
        "a sleeping gray cat on the sill and a green garden outside behind thin curtains").split()

results = json.load(open(OUT)) if os.path.exists(OUT) else []
groups = sys.argv[1:] or ["headline", "quality"]
if "headline" in groups:
    # the warm-up also gives 1660LS+ the negative run it remembers
    run("warmup", "ls", FISHERMAN, 1, 3, "warmup")
    # taking turns, forwards and backwards, so a warming card cannot favour one side
    order = ["normal", "full", "ls_first", "ls", "ls_fast"]
    for n, config in enumerate(order + order[::-1] + order):
        run("headline", config, FISHERMAN, 500 + n, 10, f"headline_{n}_{config}")
if "settings" in groups:
    # does 1660LS+ hold away from the settings it was measured on? 1660BOLT+ is the reference
    for label, text, steps, settings in (
            ("euler", PROMPTS["portrait"], 10, {"sampler": "euler", "scheduler": "simple"}),
            ("20steps", PROMPTS["portrait"], 20, {}),
            ("cfg2.5", PROMPTS["portrait"], 10, {"cfg": 2.5}),
            ("anima", ANIMA, 10, {"scheduler": "simple", "family": "anima"})):
        run("warmup", "ls", text, 4, 3, "warmup", **settings)
        for config in ("full", "ls"):
            run("settings", config, text, 700, steps, f"settings_{label}_{config}", **settings)
if "cfg1" in groups:
    # without a negative prompt, to see what it does for the picture
    for n, (name, text) in enumerate(PROMPTS.items()):
        run("cfg1", "full", text, 700 + n, 10, f"quality_{name}_cfg1", cfg=1.0)
if "ablation" in groups:
    run("warmup", "full", FISHERMAN, 2, 3, "warmup")
    for n, order in enumerate((list(CONFIGS), list(CONFIGS)[::-1])):
        for config in order:
            run("ablation", config, FISHERMAN, 600 + n, 4, f"ablation_{n}_{config}")
if "quality" in groups:
    # prompts change from image to image, so each one loads the text encoder again
    for config in ("normal", "full", "nudge", "ls", "ls_fast"):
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
if "record" in groups:
    for scene in ("portrait", "library"):
        for seed in (700, 701, 702):
            # one seed per scene also runs every step a second time, to see how much of a result repeats
            twice = (scene, seed) in (("portrait", 700), ("library", 702))
            run("record", "record_twice" if twice else "record", PROMPTS[scene], seed, 10, f"{scene}_{seed}")
