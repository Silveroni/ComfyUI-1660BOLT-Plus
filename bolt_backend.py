import ctypes
import functools
import logging
import os
import sys

import torch

import comfy.model_management
import comfy.ops
from comfy.ldm.cosmos.predict2 import MiniTrainDIT
from comfy.ldm.moss_image.model import MOSSImage
from comfy_kitchen.backends import cuda as ck_cuda
from comfy_kitchen.backends.eager import rope as ck_eager_rope
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor
from comfy_kitchen.tensor.int8_utils import _build_hadamard

from . import bolt_anima

BACKEND = "bolt1660plus"
LIB_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "libbolt.so")

_lib = None
_ready = None
_fast_activation = True
_fast_attention = True
_int8_attention = True


def _quantize(x, k, input_act, input_act_weight, input_act_eps, stream):
    # comfy-kitchen's fused activation + rotation + quantization needs exactly the 48 KB of shared memory
    # these cards have at k = 8192, but its own check asks for less than that and takes the slow route
    needed = ck_cuda._convrot_int8_fused_shared_memory_bytes(x.shape[0], k)
    limit = ck_cuda._max_dynamic_shared_memory_per_block(x)
    if needed < limit or (needed == limit and _fast_activation):
        wrap = ck_cuda._wrap_for_dlpack
        x_int8 = torch.empty((x.shape[0], k), dtype=torch.int8, device=x.device)
        x_scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
        act_weight = ck_cuda._act_weight_arg(input_act, input_act_weight, x.device, x.dtype)
        ck_cuda._C.quantize_int8_rowwise_convrot64(
            wrap(x), wrap(x_int8), wrap(x_scale), 256, False,
            ck_cuda._input_act_code(input_act), 0, wrap(act_weight), float(input_act_eps), stream)
        return x_int8, x_scale
    x = ck_cuda._apply_input_act(x, input_act, input_act_weight, input_act_eps)
    return ck_cuda.quantize_and_rotate_rowwise(x, _build_hadamard(256, device=x.device, dtype=x.dtype), 256)


def int8_linear(x, weight, weight_scale, bias=None, out_dtype=None, convrot=False, convrot_groupsize=256,
                input_act=None, input_act_weight=None, input_act_eps=0.0, residual=None, residual_scale=None):
    k = weight.shape[1]
    m = x.numel() // x.shape[-1]
    # small, biased or non-float32 calls gain nothing here, comfy-kitchen keeps them
    if (m < 256 or bias is not None or residual is not None or x.dtype != torch.float32 or out_dtype != torch.float32
            or not convrot or convrot_groupsize != 256 or k % 256 or k > ck_cuda._CONVROT_FUSED_MAX_K
            or not weight.is_contiguous() or weight.data_ptr() % 16):
        return ck_cuda.int8_linear(x, weight, weight_scale, bias, out_dtype, convrot, convrot_groupsize,
                                   input_act, input_act_weight, input_act_eps, residual, residual_scale)

    n = weight.shape[0]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    x_int8, x_scale = _quantize(x.reshape(m, x.shape[-1]).contiguous(), k, input_act, input_act_weight, input_act_eps, stream)
    weight_scale = ck_cuda._int8_weight_scale_arg(weight_scale, x.device)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    error = _lib.bolt_int8_gemm(x_int8.data_ptr(), weight.data_ptr(), x_scale.data_ptr(), weight_scale.data_ptr(), out.data_ptr(),
                                m, n, k, weight_scale.numel(), stream)
    if error:
        raise RuntimeError(f"1660BOLT+: CUDA error {error} in the INT8 kernel")
    return out.reshape(*x.shape[:-1], n)


def _rms_rope(x, freqs_cis, scale, epsilon):
    b, m, heads, dim = x.shape
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for i in range(b):
        error = _lib.bolt_rms_rope(x[i].data_ptr(), freqs_cis.data_ptr(), scale.data_ptr(), out[i].data_ptr(), m, heads, x.stride(1), epsilon, stream)
        if error:
            raise RuntimeError(f"1660BOLT+: CUDA error {error} in the RoPE kernel")
    return out


def rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    k_scale = q_scale if k_scale is None else k_scale
    # comfy-kitchen fuses this for half precision only, float32 took five separate steps
    if (not _fast_attention or rot_dim or freqs_cis.shape != (1, q.shape[1], 1, 64, 2, 2) or q.shape != k.shape or not freqs_cis.is_contiguous()
            or any(t.dtype != torch.float32 or t.data_ptr() % 16 for t in (q, k, freqs_cis, q_scale, k_scale))
            or any(t.shape[-1] != 128 or t.stride(3) != 1 or t.stride(2) != 128 or t.stride(1) % 4 for t in (q, k))):
        return ck_eager_rope.rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
    return _rms_rope(q, freqs_cis, q_scale, epsilon), _rms_rope(k, freqs_cis, k_scale, epsilon)


def _attention(q, k, v, heads):
    b, m, dim = q.shape
    n = k.shape[1]
    padded = -(-n // 64) * 64
    out = torch.empty((b, m, dim), dtype=torch.float32, device=q.device)
    q_int8 = torch.empty((m, dim), dtype=torch.int8, device=q.device)
    k_int8 = torch.empty((n, dim), dtype=torch.int8, device=q.device)
    q_scale = torch.empty(m * heads, dtype=torch.float32, device=q.device)
    k_scale = torch.empty(n * heads, dtype=torch.float32, device=q.device)
    v_half = torch.empty((dim, padded), dtype=torch.float16, device=q.device)
    v_min, v_max = v.aminmax()
    v_mul = 16.0 / torch.maximum(-v_min, v_max).clamp(min=1e-6)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    for i in range(b):
        error = _lib.bolt_attention(q[i].data_ptr(), k[i].data_ptr(), v[i].data_ptr(), v_mul.data_ptr(), q_int8.data_ptr(), q_scale.data_ptr(),
                                    k_int8.data_ptr(), k_scale.data_ptr(), v_half.data_ptr(), out[i].data_ptr(),
                                    heads, m, n, padded, v.stride(1), (dim // heads) ** -0.5, stream)
        if error:
            raise RuntimeError(f"1660BOLT+: CUDA error {error} in the attention kernel")
    return out


def _attention_int8(q, k, v, heads):
    b, m, dim = q.shape
    n = k.shape[1]
    padded = -(-n // 128) * 128
    out = torch.empty((b, m, dim), dtype=torch.float32, device=q.device)
    q_int8, k_int8, v_int8 = (torch.empty((rows, dim), dtype=torch.int8, device=q.device) for rows in (m, n, padded))
    q_scale, k_scale, v_scale = (torch.empty(rows * heads, dtype=torch.float32, device=q.device) for rows in (m, n, n))
    stream = torch.cuda.current_stream(q.device).cuda_stream
    for i in range(b):
        error = _lib.bolt_attention8(q[i].data_ptr(), k[i].data_ptr(), v[i].data_ptr(), q_int8.data_ptr(), q_scale.data_ptr(), k_int8.data_ptr(), k_scale.data_ptr(),
                                     v_int8.data_ptr(), v_scale.data_ptr(), out[i].data_ptr(), heads, m, n, padded, v.stride(1), (dim // heads) ** -0.5, stream)
        if error:
            raise RuntimeError(f"1660BOLT+: CUDA error {error} in the INT8 attention kernel")
    return out


def attention_override(func, q, k, v, heads, *args, **kwargs):
    # everything but long unmasked float32 attention with 128 dims per head stays with ComfyUI
    if (args or kwargs.get("mask") is not None or kwargs.get("skip_output_reshape") or kwargs.get("scale") is not None
            or kwargs.get("low_precision_attention", True) is False
            or any(t.dtype != torch.float32 for t in (q, k, v))):
        return func(q, k, v, heads, *args, **kwargs)
    if kwargs.get("skip_reshape"):
        # [B, H, S, 128] layout (e.g. Cosmos/Anima self-attention); keep short text cross-attention on ComfyUI's fp32 path
        if (any(t.ndim != 4 or t.shape[1] != heads or t.shape[3] != 128 for t in (q, k, v))
                or q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0] or k.shape[2] != v.shape[2]
                or q.shape[2] < 256 or k.shape[2] < 256):
            return func(q, k, v, heads, *args, **kwargs)
        q, k, v = (t.transpose(1, 2).reshape(t.shape[0], t.shape[2], heads * 128).contiguous() for t in (q, k, v))
        return (_attention_int8 if _int8_attention else _attention)(q, k, v, heads)
    if q.shape[-1] != heads * 128 or k.shape[-1] != heads * 128 or q.shape[1] < 256:
        return func(q, k, v, heads, *args, **kwargs)
    if v.stride(2) != 1 or v.stride(1) % 4 or v.data_ptr() % 16:
        v = v.contiguous()
    return (_attention_int8 if _int8_attention else _attention)(q.contiguous(), k.contiguous(), v, heads)


def _check(error, name):
    if error:
        raise RuntimeError(f"1660BOLT+: CUDA error {error} in the {name} kernel")


def _quantize_rows(x, stream, modulation=None, eps=0.0):
    m, k = x.shape
    x_int8 = torch.empty((m, k), dtype=torch.int8, device=x.device)
    x_scale = torch.empty(m, dtype=torch.float32, device=x.device)
    weight, scale, shift = (t.data_ptr() for t in modulation) if modulation else (None, None, None)
    _check(_lib.bolt_quantize_rows(x.data_ptr(), weight, scale, shift, x_int8.data_ptr(), x_scale.data_ptr(), m, k, x.dtype == torch.float16, eps, stream), "quantize")
    return x_int8, x_scale


def _linear(linear, x, x_quantized, stream, situ=False, gate=None):
    """INT8 linear on quantized rows. With gate it adds y * gate to x in place, otherwise x only names the dtype and device."""
    comfy.ops.run_every_op()
    x_int8, x_scale = x_quantized
    m, k = x_int8.shape
    with comfy.ops.CastBiasWeightContext(linear, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (weight, _):
        n = weight.shape[0]
        w_scale = ck_cuda._int8_weight_scale_arg(weight._params.scale, x.device)
        inputs = (x_int8.data_ptr(), weight._qdata.data_ptr(), x_scale.data_ptr(), w_scale.data_ptr())
        if gate is not None:
            _check(_lib.bolt_int8_residual(*inputs, gate.data_ptr(), x.data_ptr(), m, n, k, w_scale.numel(), stream), "INT8")
            return x
        out = torch.empty((m, n // 2 if situ else n), dtype=torch.float16 if situ else torch.float32, device=x.device)
        _check((_lib.bolt_int8_situ if situ else _lib.bolt_int8_gemm)(*inputs, out.data_ptr(), m, n, k, w_scale.numel(), stream), "INT8")
        return out


def _modulated_rows(x, norm, scale, shift, stream):
    weight, _, offload_stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
    out = _quantize_rows(x, stream, (weight, scale, shift), norm.eps)
    comfy.ops.uncast_bias_weight(norm, weight, None, offload_stream)
    return out


def _attend_qkv(qkv, pe, q_weight, k_weight, heads, eps, stream):
    m = qkv.shape[0]
    padded = -(-m // 128) * 128
    out = torch.empty((m, heads * 128), dtype=torch.float32, device=qkv.device)
    q_int8, k_int8, v_int8 = (torch.empty((rows, heads * 128), dtype=torch.int8, device=qkv.device) for rows in (m, m, padded))
    q_scale, k_scale, v_scale = (torch.empty(m * heads, dtype=torch.float32, device=qkv.device) for _ in range(3))
    _check(_lib.bolt_attention8_qkv(qkv.data_ptr(), pe.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(), q_int8.data_ptr(), q_scale.data_ptr(), k_int8.data_ptr(), k_scale.data_ptr(),
                                    v_int8.data_ptr(), v_scale.data_ptr(), out.data_ptr(), heads, m, padded, 128 ** -0.5, eps, stream), "attention")
    return out


def _qkv_attention(block, qkv, pe, stream):
    q_weight, _, q_stream = comfy.ops.cast_bias_weight(block.q_norm, qkv, offloadable=True)
    k_weight, _, k_stream = comfy.ops.cast_bias_weight(block.k_norm, qkv, offloadable=True)
    out = _attend_qkv(qkv, pe, q_weight, k_weight, block.num_heads, block.q_norm.eps, stream)
    comfy.ops.uncast_bias_weight(block.q_norm, q_weight, None, q_stream)
    comfy.ops.uncast_bias_weight(block.k_norm, k_weight, None, k_stream)
    return out


def _run_block(block, x, mod, pe):
    """A MOSS-Image block without the round trips through video memory between its small steps. Updates x in place like the original."""
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rows = x[0]
    qkv = _linear(block.proj["qkv"], rows, _modulated_rows(rows, block.norm1, mod[1], mod[0], stream), stream)
    out = _qkv_attention(block, qkv, pe, stream)
    del qkv
    _linear(block.proj["o"], rows, _quantize_rows(out, stream), stream, gate=mod[2])
    del out
    y = _linear(block.proj["ffn_up_gate"], rows, _modulated_rows(rows, block.norm2, mod[4], mod[3], stream), stream, situ=True)
    _linear(block.proj["ffn_down"], rows, _quantize_rows(y, stream), stream, gate=mod[5])
    return x


def _int8_convrot(linear):
    weight = linear.weight
    if (not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout" or linear.bias is not None or len(linear.weight_function)
            or weight.dtype != torch.float32 or getattr(linear, "comfy_force_cast_weights", False) or getattr(linear, "pre_quant_scale", None) is not None or getattr(linear, "comfy_force_forward", False) or getattr(linear, "_full_precision_mm", False)):
        return False
    params = weight._params
    return params.convrot and params.convrot_groupsize == 256 and not params.transposed and not params.tiled and weight.shape[1] % 512 == 0 and weight.shape[1] <= 8192


def _block_replacement(block, args, extra):
    x, mod, pe = args["img"], args["mod"], args["pe"]
    if (x.shape[0] != 1 or x.shape[1] < 256 or x.dtype != torch.float32 or not x.is_contiguous() or pe.dtype != torch.float32 or pe.shape != (1, x.shape[1], 1, 64, 2, 2) or not pe.is_contiguous()
            or any(t.shape != (1, 1, x.shape[2]) or t.dtype != torch.float32 or t.data_ptr() % 16 for t in mod)):
        return extra["original_block"](args)
    return {"img": _run_block(block, x, mod, pe)}


def _with_fused_blocks(model, transformer_options, kwargs):
    # references, masks, training and other nodes' patches stay with ComfyUI's own block
    if (comfy.model_management.in_training or transformer_options.get("optimized_attention_override") is not attention_override or len(kwargs.get("ref_latents", ())) or kwargs.get("ref_kv") is not None or kwargs.get("context_attention_bias") is not None):
        return transformer_options
    replace = transformer_options.get("patches_replace", {})
    dit = dict(replace.get("dit", {}))
    for i, block in enumerate(model.layers):
        if block.fused_qkv and ("single_block", i) not in dit and all(_int8_convrot(linear) for linear in block.proj.values()):
            dit[("single_block", i)] = functools.partial(_block_replacement, block)
    return {**transformer_options, "patches_replace": {**replace, "dit": dit}}


def _matches_comfy_kitchen():
    g = torch.Generator("cuda").manual_seed(0)
    scale = torch.rand((200, 1), device="cuda", generator=g) * 1e-3
    for k, act in ((3072, None), (3072, "situ"), (8192, "situ")):
        weight = torch.randint(-127, 128, (200, k), dtype=torch.int8, device="cuda", generator=g)
        x = torch.randn((1, 300, k * (2 if act else 1)), device="cuda", generator=g)
        args = (x, weight, scale, None, torch.float32, True, 256, act)
        out, expected = int8_linear(*args), ck_cuda.int8_linear(*args)
        # the k = 8192 shortcut may round a value to the neighbouring INT8 step
        if not (torch.equal(out, expected) if k == 3072 else (out - expected).norm() < 1e-3 * expected.norm()):
            return False
    x = torch.randn((1, 300, 1152), device="cuda", generator=g)
    q, k, v = x.chunk(3, dim=-1)
    args = (q.view(1, 300, 3, 128), k.view(1, 300, 3, 128), torch.randn((1, 300, 1, 64, 2, 2), device="cuda", generator=g), torch.rand(128, device="cuda", generator=g))
    if any((a - b).norm() > 1e-5 * b.norm() for a, b in zip(rms_rope_split_half(*args), ck_eager_rope.rms_rope_split_half(*args))):
        return False
    expected = torch.nn.functional.scaled_dot_product_attention(*(t.view(1, 300, 3, 128).transpose(1, 2) for t in (q, k, v))).transpose(1, 2).reshape(1, 300, 384)
    return all(bool((f(q.contiguous(), k.contiguous(), v, 3) - expected).norm() < 5e-2 * expected.norm()) for f in (_attention, _attention_int8))



def _fused_steps_match():
    """The merged kernels against the separate steps they replace."""
    g = torch.Generator("cuda").manual_seed(0)
    stream = torch.cuda.current_stream().cuda_stream
    close = lambda a, b, limit: bool((a.float() - b.float()).norm() < limit * b.float().norm())
    x = torch.randn((300, 3072), device="cuda", generator=g)
    weight, scale, shift, gate = torch.rand((4, 1, 1, 3072), device="cuda", generator=g)
    hadamard = _build_hadamard(256, device=x.device, dtype=x.dtype)
    rows, row_scale = _quantize_rows(x, stream, (weight, scale, shift), 1e-6)
    normed = torch.nn.functional.rms_norm(x, (3072,), eps=1e-6) * weight[0] * (1 + scale[0]) + shift[0]
    for a, a_scale, source in ((rows, row_scale, normed), (*_quantize_rows(x, stream), x), (*_quantize_rows(x.half(), stream), x.half().float())):
        expected, expected_scale = ck_cuda.quantize_and_rotate_rowwise(source, hadamard, 256)
        if not close(a, expected, 1e-2) or not close(a_scale, expected_scale.flatten(), 1e-5):
            return False

    w = torch.randint(-127, 128, (3072, 3072), dtype=torch.int8, device="cuda", generator=g)
    w_scale = torch.rand(3072, device="cuda", generator=g) * 1e-3
    out, added, activated = torch.empty_like(x), x.clone(), torch.empty((300, 1536), dtype=torch.float16, device="cuda")
    inputs = (rows.data_ptr(), w.data_ptr(), row_scale.data_ptr(), w_scale.data_ptr())
    _check(_lib.bolt_int8_gemm(*inputs, out.data_ptr(), 300, 3072, 3072, 3072, stream), "INT8")
    _check(_lib.bolt_int8_residual(*inputs, gate.data_ptr(), added.data_ptr(), 300, 3072, 3072, 3072, stream), "INT8")
    _check(_lib.bolt_int8_situ(*inputs, activated.data_ptr(), 300, 3072, 3072, 3072, stream), "INT8")
    if not close(added, x + out * gate[0], 1e-5) or not close(activated, ck_cuda._apply_input_act(out, "situ", None, 0.0), 1e-3):
        return False

    qkv = torch.randn((300, 1152), device="cuda", generator=g)
    pe = torch.randn((1, 300, 1, 64, 2, 2), device="cuda", generator=g)
    q_weight, k_weight = torch.rand((2, 128), device="cuda", generator=g)
    q, k, v = qkv.unsqueeze(0).chunk(3, dim=-1)
    expected = _attention_int8(*(_rms_rope(t.view(1, 300, 3, 128), pe, w, 1e-6).flatten(2) for t, w in ((q, q_weight), (k, k_weight))), v, 3)
    return close(_attend_qkv(qkv, pe, q_weight, k_weight, 3, 1e-6, stream), expected[0], 1e-2)


def ready():
    """Load the kernel once and check it against comfy-kitchen, whose private helpers it relies on."""
    global _lib, _ready
    if _ready is not None:
        return _ready
    _ready = False
    if not registry.is_available("cuda") or torch.cuda.get_device_capability() != (7, 5):
        logging.warning("1660BOLT+: needs a GTX 16-series card and comfy-kitchen's CUDA backend, using ComfyUI's own code.")
        return False
    try:
        _lib = ctypes.CDLL(LIB_PATH)
        _lib.bolt_int8_gemm.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        _lib.bolt_attention.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        _lib.bolt_attention8.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        _lib.bolt_int8_residual.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        _lib.bolt_int8_situ.argtypes = _lib.bolt_int8_gemm.argtypes
        _lib.bolt_quantize_rows.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
        _lib.bolt_attention8_qkv.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
        _lib.bolt_rms_rope.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
        _ready = _matches_comfy_kitchen() and _fused_steps_match()
        reason = "results differ from ComfyUI"
    except (OSError, AttributeError, TypeError, RuntimeError) as e:
        reason = e
    if _ready:
        registry.register(BACKEND, sys.modules[__name__], {"int8_linear": registry.get_constraints("cuda", "int8_linear"),
                                                               "rms_rope_split_half": registry.get_constraints("eager", "rms_rope_split_half")})
        logging.info("1660BOLT+: INT8 and attention kernels active.")
    else:
        logging.warning(f"1660BOLT+: self-check failed ({reason}), using ComfyUI's own code.")
    return _ready


def forward_wrapper(fast_activation, fast_attention, int8_attention, fused_layers, executor, *args, **kwargs):
    global _fast_activation, _fast_attention, _int8_attention
    _fast_activation, _fast_attention, _int8_attention = fast_activation, fast_attention, int8_attention
    if fused_layers and fast_activation and fast_attention and int8_attention and isinstance(executor.class_obj, MOSSImage):
        x, timestep, context, transformer_options = args
        args = (x, timestep, context, _with_fused_blocks(executor.class_obj, transformer_options, kwargs))
    elif fused_layers and fast_attention and int8_attention and isinstance(executor.class_obj, MiniTrainDIT):
        x, timestep, context = args[:3]
        fps, padding_mask = (*args[3:5], None, None)[:2]
        transformer_options = kwargs.get("transformer_options", {})
        # with enough memory ComfyUI puts both prompts into one double run, two single ones are faster here
        runs = [(x[i:i + 1], timestep[i:i + 1], context[i:i + 1]) for i in range(x.shape[0])]
        # another node's attention stays in charge, as for MOSS-Image
        if (transformer_options.get("optimized_attention_override") is attention_override and (len(runs) == 1 or (fps is None and padding_mask is None))
                and all(bolt_anima.can_run_fused(executor.class_obj, *run, transformer_options) for run in runs)):
            with registry.use_backend(BACKEND):
                return torch.cat([bolt_anima.forward_fused(_lib, executor.class_obj, *run, fps=fps, padding_mask=padding_mask, fast_activation=fast_activation, **kwargs) for run in runs])
    # functions this backend does not have still go to comfy-kitchen's usual choice
    with registry.use_backend(BACKEND):
        return executor(*args, **kwargs)
