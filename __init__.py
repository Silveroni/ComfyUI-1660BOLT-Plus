import functools

import comfy.patcher_extension
from comfy_api.latest import ComfyExtension, io

from . import bolt_backend


class Bolt1660(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1660BOLT+",
            display_name="1660BOLT+",
            category="model/patch",
            description="Runs a model's INT8 layers and attention with kernels built for GTX 16-series cards. Bypass the node to compare speed.",
            inputs=[
                io.Model.Input("model", tooltip="An INT8 convrot model, such as Jib Mix Moss."),
                io.Boolean.Input("fast_activation", default=True, tooltip="Uses the fast route for the feed-forward activation. About 1 value in 100,000 rounds differently. Turn off, together with fast_attention, for results identical to ComfyUI's own."),
                io.Boolean.Input("fast_attention", default=True, optional=True, tooltip="Runs attention in INT8 and half precision, over twice as fast with an error of about 1%. Turn off to use ComfyUI's attention."),
                io.Boolean.Input("int8_attention", default=True, optional=True, tooltip="Computes all of fast_attention in INT8, about a third faster with a similar error. Turn off for 1660BOLT's results."),
                io.Boolean.Input("fused_layers", default=True, optional=True, tooltip="Runs each layer's small steps inside the big ones, for MOSS-Image models. Needs the other three switches on."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, fast_activation, fast_attention=True, int8_attention=True, fused_layers=True) -> io.NodeOutput:
        if not bolt_backend.ready():
            return io.NodeOutput(model)
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "1660BOLT+",
                               functools.partial(bolt_backend.forward_wrapper, fast_activation, fast_attention, int8_attention, fused_layers))
        if fast_attention:
            m.model_options["transformer_options"]["optimized_attention_override"] = bolt_backend.attention_override
        return io.NodeOutput(m)


class BoltExtension(ComfyExtension):
    async def get_node_list(self):
        return [Bolt1660]


async def comfy_entrypoint():
    return BoltExtension()
