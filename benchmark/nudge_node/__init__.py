"""Control for the quality comparison: changes the model's input by one float32 rounding step, nothing else."""
import comfy.patcher_extension


def nudge(executor, x, *args, **kwargs):
    return executor(x * (1 + 1.2e-7), *args, **kwargs)


class NudgeInput:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"

    def patch(self, model):
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "nudge", nudge)
        return (m,)


NODE_CLASS_MAPPINGS = {"NudgeInput": NudgeInput}
