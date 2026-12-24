"""One model run at a time: GPU time per kernel and the change of the output, normal ComfyUI against 1660BOLT+.

    cd ComfyUI && python custom_nodes/ComfyUI-1660BOLT-Plus/benchmark/model_level.py result.json
"""
import collections
import json
import os
import sys
import time

OUT = os.path.abspath(sys.argv[1])
sys.path[:0] = [os.getcwd(), os.environ.get("BOLT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))]
sys.argv = sys.argv[:1]

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import bolt_backend as bolt  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import nodes  # noqa: E402

PROMPT = "Portrait photo of an elderly fisherman in a wool sweater holding a rope with both hands on a harbour pier, soft evening light, detailed weathered face"
CONFIGS = {"normal": None, "int8_kernel": (False, False, False, False), "fast_attention": (True, True, False, False), "int8_attention": (True, True, True, False), "full": (True, True, True, True)}
result = {"change": [], "kernels": {}, "seconds": {}}


def call(config, executor, x, timestep, context, options, **kwargs):
    if CONFIGS[config] is None:
        return executor(x, timestep, context, options, **kwargs)
    if CONFIGS[config][1]:
        options = {**options, "optimized_attention_override": bolt.attention_override}
    return bolt.forward_wrapper(*CONFIGS[config], executor, x, timestep, context, options, **kwargs)


def kernels(config, *args, **kwargs):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        call(config, *args, **kwargs)
        torch.cuda.synchronize()
    times = collections.Counter()
    for e in p.profiler.kineto_results.events():
        if "cuda" in str(e.device_type()).lower():
            times[e.name()[:160]] += e.duration_ns() / 1e6
    return {k: round(v, 3) for k, v in times.most_common()}


def measure(executor, x, *args, **kwargs):
    step = len(result["change"])
    base = call("normal", executor, x, *args, **kwargs)
    change = lambda o: ((o - base).norm() / base.norm()).item()
    row = {"sigma": args[0][0].item()}
    for config in list(CONFIGS)[1:]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        row[config] = change(call(config, executor, x, *args, **kwargs))
        result["seconds"].setdefault(config, []).append(round(time.perf_counter() - start, 3))
    row["nudge_up"] = change(call("normal", executor, x * (1 + 1.2e-7), *args, **kwargs))
    row["nudge_down"] = change(call("normal", executor, x * (1 - 1.2e-7), *args, **kwargs))
    result["change"].append(row)
    print(row, flush=True)
    if step == 1:
        for config in ("normal", "full"):
            result["kernels"][config] = kernels(config, executor, x, *args, **kwargs)
    return base


with torch.inference_mode():
    clip = nodes.CLIPLoader().load_clip("qwen3.5_9b_w4a8_gptq.safetensors", "moss_image")[0]
    positive = nodes.CLIPTextEncode().encode(clip, PROMPT)[0]
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    model = nodes.UNETLoader().load_unet("Jib_Mix_Moss_V4_E_00001-int8_convrot.safetensors", "default")[0].clone()
    assert bolt.ready()
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "measure", measure)
    nodes.common_ksampler(model, 5, 4, 1.0, "er_sde", "bong_tangent", positive, positive, {"samples": torch.zeros(1, 128, 78, 52)})
json.dump(result, open(OUT, "w"), indent=1)
print(result["seconds"])
