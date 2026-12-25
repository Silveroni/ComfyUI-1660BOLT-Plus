import functools

from comfy.patcher_extension import CallbacksMP, WrappersMP
from comfy_api.latest import ComfyExtension, io

from . import bolt_anima, bolt_backend, ls_guidance


def kernel_inputs():
    """What both nodes ask for."""
    return [
        io.Model.Input("model", tooltip="An INT8 convrot model, such as Jib Mix Moss."),
        io.Boolean.Input("fast_activation", default=True, tooltip="Uses the fast route for the feed-forward activation. About 1 value in 100,000 rounds differently."),
        io.Boolean.Input("fast_attention", default=True, optional=True, tooltip="Runs attention in INT8 and half precision, over twice as fast with an error of about 1%. Turn off to use ComfyUI's attention."),
        io.Boolean.Input("int8_attention", default=True, optional=True, tooltip="Computes all of fast_attention in INT8, about a third faster with a similar error."),
        io.Boolean.Input("fused_layers", default=True, optional=True, tooltip="Runs each layer's small steps inside the big ones, for MOSS-Image and Anima/Cosmos Predict2 models. Needs the three switches above on."),
    ]


def add_kernels(model, fast_activation, fast_attention, int8_attention, fused_layers):
    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "1660BOLT+",
                               functools.partial(bolt_backend.forward_wrapper, fast_activation, fast_attention, int8_attention, fused_layers))
    if fused_layers:
        model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "1660BOLT+", bolt_anima.outer_sample)
        model.add_callback_with_key(CallbacksMP.ON_APPLY_HOOKS, "1660BOLT+", bolt_anima.on_apply_hooks)
    if fast_attention:
        model.model_options["transformer_options"]["optimized_attention_override"] = bolt_backend.attention_override


class Bolt1660(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1660BOLT+",
            display_name="1660BOLT+",
            category="model/patch",
            description="Runs a model's INT8 layers and attention with kernels built for GTX 16-series cards. With all switches off the results are identical to ComfyUI's own. Bypass the node to compare speed.",
            inputs=kernel_inputs(),
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, fast_activation, fast_attention=True, int8_attention=True, fused_layers=True) -> io.NodeOutput:
        if not bolt_backend.ready():
            return io.NodeOutput(model)
        m = model.clone()
        add_kernels(m, fast_activation, fast_attention, int8_attention, fused_layers)
        return io.NodeOutput(m)


class LS1660(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1660LS+",
            display_name="1660LS+",
            category="model/patch",
            description="1660BOLT+'s kernels for GTX 16-series cards, plus fewer model runs for the negative prompt. Bypass the node to compare speed.",
            inputs=kernel_inputs() + [
                io.Boolean.Input("fast_negative", default=True, optional=True, tooltip="Gives the negative prompt its own model run in the first steps only. Later steps keep its last measured effect and let it fade the way the real one does. Turn off for 1660BOLT+'s results."),
                io.Float.Input("negative_until", default=0.93, min=0.0, max=0.99, step=0.01, optional=True, tooltip="The negative prompt gets its own model run while the noise level is above this. 0.93 is the first 3 of 10 steps. 0.96 is the first 2: about 3 s faster, but more details of the picture can change."),
                io.Boolean.Input("remember_first_step", default=True, optional=True, tooltip="In the first step the negative prompt's model run is nearly the same for every seed. It is made once per negative prompt and reused, which saves every later picture one more model run, with new prompts too."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, fast_activation, fast_attention=True, int8_attention=True, fused_layers=True,
                fast_negative=True, negative_until=0.93, remember_first_step=True) -> io.NodeOutput:
        switches = (fast_activation, fast_attention, int8_attention, fused_layers)
        kernels = bolt_backend.ready()
        ls_guidance.check_source(model, (kernels, *switches))
        if not kernels and not fast_negative:
            return io.NodeOutput(model)
        m = model.clone()
        if kernels:
            add_kernels(m, *switches)
        if fast_negative:
            # this part needs no special card
            m.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "1660LS+", functools.partial(ls_guidance.outer_sample, negative_until, remember_first_step))
            m.add_wrapper_with_key(WrappersMP.CALC_COND_BATCH, "1660LS+", ls_guidance.calc_cond_batch)
        return io.NodeOutput(m)


class BoltExtension(ComfyExtension):
    async def get_node_list(self):
        return [Bolt1660, LS1660]


async def comfy_entrypoint():
    return BoltExtension()
