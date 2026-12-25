"""1660LS+: fewer model runs for the negative prompt.

With CFG above 1 every step runs the model twice, once with the prompt (cond) and once with the negative prompt
(uncond), and the picture is steered by the difference d = cond - uncond. Measured on Jib Mix Moss V4:

- d decides the picture while the noise level sigma is high. After that it shrinks quickly, about like
  sigma * sigma / (1 - sigma), and a d measured earlier and shrunk by that rule gives the same picture.
- At sigma 1, where a picture starts from pure noise, the negative run hardly depends on the noise: another seed's
  uncond is off by about 7% of d. It belongs to the negative prompt.

So the negative prompt gets its own model run only while sigma is above a limit. Below it the last measured d is
kept and shrunk. The first step takes its uncond from one run per negative prompt, made on a fixed noise, so every
later picture skips that run too and a seed gives the same picture whatever was made before it. The sampler still
gets a cond and an uncond in every step, so CFG and everything built on it work as before.
"""
import collections
import hashlib
import logging
import weakref

import torch

import comfy.model_patcher
import comfy.model_sampling

RUN = "ls1660_run"
REMEMBERED = 16
PURE_NOISE = 0.999
# the first step's uncond per (negative prompt, model, picture size): the most recent ones, on the CPU, about 2 MB each
_remembered = collections.OrderedDict()
_source = None  # the model and kernel switches that the remembered runs were made with
_plain = (int, float, str, bool, type(None))


def size(sigma):
    """How the size of d changes with the noise level."""
    clipped = min(sigma, 0.99)
    return sigma * (clipped / (1 - clipped))


def fingerprint(cond):
    """A fingerprint of everything one prompt gives the model, or None when it holds something that cannot be compared."""
    h = hashlib.sha1()
    for entry in cond:
        h.update(b";")
        # uuid is new in every run. model_conds is what the model receives, for some models more than the prompt, such as an input picture
        values = {name: value for name, value in entry.items() if name not in ("uuid", "model_conds")}
        values.update({f"model_conds.{name}": getattr(value, "cond", value) for name, value in entry.get("model_conds", {}).items()})
        for name in sorted(values):
            value = values[name]
            if isinstance(value, torch.Tensor):
                h.update(f"{name}{tuple(value.shape)}".encode() + value.detach().to("cpu", torch.float32).numpy().tobytes())
            elif isinstance(value, _plain) or (isinstance(value, (tuple, list)) and all(isinstance(v, _plain) for v in value)):
                h.update(f"{name}={value!r}".encode())
            else:
                return None
    return h.hexdigest()


def first_noise(x_in):
    """The noise that stands in for every seed's in the negative run of the first step."""
    shape = (1,) + tuple(x_in.shape[1:])
    return torch.randn(shape, generator=torch.Generator().manual_seed(1660)).to(x_in)


def check_source(model, switches):
    """Forgets the remembered runs when the node gets another model or other kernel switches: results change then."""
    global _source
    if _source is None or _source[0]() is not model or _source[1] != switches:
        _remembered.clear()
        _source = (weakref.ref(model), switches)


class Run:
    """One sampling run."""

    def __init__(self, until, remember):
        self.until, self.remember = until, remember
        self.started = False
        self.key = None
        self.kept = None  # the last measured d, divided by its expected size
        self.counts = collections.Counter()

    def start(self, model, conds, x_in, sigma):
        self.started = True
        entries = [entry for cond in conds for entry in cond]
        if not isinstance(model.model_sampling, comfy.model_sampling.CONST):
            # the rule for d's size was measured on a flow model, where sigma runs from 1 to 0
            self.until = None
            logging.info("1660LS+: fast_negative is for flow models such as MOSS-Image, this model keeps its two runs per step.")
        elif any(entry.get(name) is not None for entry in entries for name in ("hooks", "timestep_start", "timestep_end")):
            # prompts that change during sampling: a kept d would belong to another prompt
            self.until = None
        if self.until is not None and self.remember and sigma >= PURE_NOISE:
            key = fingerprint(conds[1])
            if key is not None:
                patcher = getattr(model, "current_patcher", None)
                self.key = (key, getattr(patcher, "patches_uuid", None), tuple(x_in.shape[1:]))

    def keep(self, sigma, d):
        self.kept = d / size(sigma)

    def report(self):
        counts, calls = self.counts, sum(self.counts.values())
        if calls:
            first = ", its first step was measured for the next pictures too" if counts["measured"] else ", its first step came from memory" if counts["remembered"] else ""
            logging.info(f"1660LS+: {calls + counts['real'] + counts['measured']} model runs instead of {2 * calls}. "
                         f"The negative prompt had its own run in {counts['real']} of {calls} steps{first}.")


def calc_cond_batch(executor, model, conds, x_in, timestep, model_options):
    run = model_options["transformer_options"].get(RUN)
    if run is None or len(conds) != 2 or conds[0] is None or conds[1] is None:
        return executor(model, conds, x_in, timestep, model_options)
    sigma = timestep.flatten()[0].item()
    if not run.started:
        run.start(model, conds, x_in, sigma)
    if run.until is None:
        return executor(model, conds, x_in, timestep, model_options)
    if run.key is not None and sigma >= PURE_NOISE:
        if run.key in _remembered:
            _remembered.move_to_end(run.key)
            run.counts["remembered"] += 1
        else:
            _remembered[run.key] = executor(model, [None, conds[1]], first_noise(x_in), timestep.flatten()[:1], model_options)[1].cpu()
            while len(_remembered) > REMEMBERED:
                _remembered.popitem(last=False)
            run.counts["measured"] += 1
        cond = executor(model, [conds[0], None], x_in, timestep, model_options)[0]
        uncond = _remembered[run.key].to(cond).expand_as(cond)
        run.keep(sigma, cond - uncond)
        return [cond, uncond]
    if sigma > run.until or run.kept is None:
        out = executor(model, conds, x_in, timestep, model_options)
        run.keep(sigma, out[0] - out[1])
        run.counts["real"] += 1
        return out
    cond = executor(model, [conds[0], None], x_in, timestep, model_options)[0]
    run.counts["kept"] += 1
    return [cond, cond - run.kept * size(sigma)]


def outer_sample(until, remember, executor, *args, **kwargs):
    guider = executor.class_obj
    original = guider.model_options
    guider.model_options = comfy.model_patcher.create_model_options_clone(original)
    run = guider.model_options["transformer_options"][RUN] = Run(until, remember)
    try:
        return executor(*args, **kwargs)
    finally:
        guider.model_options = original
        run.report()
