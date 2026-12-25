"""Saves what the model returned in every step, with the prompt and with the negative prompt. guidance.py reads the files."""
import functools
import os

import torch

import comfy.patcher_extension


def record(files, twice, executor, model, conds, x_in, timestep, model_options):
    out = executor(model, conds, x_in, timestep, model_options)
    sigmas = model_options["transformer_options"]["sample_sigmas"].to(timestep.device)
    step = (sigmas - timestep[0]).abs().argmin().item() + 1
    saved = {"sigma": timestep[0].item(), "x": x_in.cpu(), "cond": out[0].cpu(), "uncond": out[1].cpu()}
    if twice:
        # the same step with its input changed by one float32 rounding step: what comes out the same is signal, the rest is rounding noise
        again = executor(model, conds, x_in * (1 + 1.2e-7), timestep, model_options)
        saved.update(cond_again=again[0].cpu(), uncond_again=again[1].cpu())
    os.makedirs(os.path.dirname(files), exist_ok=True)
    torch.save(saved, f"{files}_step{step:02d}.pt")
    return out


class RecordRuns:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "files": ("STRING", {"default": "/tmp/recording"}), "twice": ("BOOLEAN", {"default": False})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"

    def patch(self, model, files, twice):
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, "record", functools.partial(record, files, twice))
        return (m,)


NODE_CLASS_MAPPINGS = {"RecordRuns": RecordRuns}
