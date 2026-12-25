"""Fused Anima / Cosmos Predict2 DiT block execution for 1660BOLT+ on GTX 16-series (sm_75).

Combines libbolt.so CUDA kernels (bolt_quantize_rows, bolt_int8_gemm, bolt_int8_residual,
bolt_rms_rope, bolt_attention8) with Triton kernels (fused LayerNorm+AdaLN, in-place
per-head RMSNorm), shared QKV/context quantization, fused GELU+ConvRot+INT8, and
bit-exact CFG timestep AdaLN caching + optional cross-attention K/V caching.
"""
from __future__ import annotations

import logging
import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management
import comfy.ops as cops
from comfy_kitchen.backends import cuda as ck_cuda
from comfy_kitchen.tensor import QuantizedTensor

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_TRITON_DISABLED = False


if _HAS_TRITON:
    @triton.jit
    def _fused_ln_adaln_kernel(
        X, SCALE, SHIFT, OUT,
        stride_x, stride_o,
        D: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        x = tl.load(X + row * stride_x + offs).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = x - mean
        var = tl.sum(xc * xc, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        s = tl.load(SCALE + offs).to(tl.float32)
        b = tl.load(SHIFT + offs).to(tl.float32)
        tl.store(OUT + row * stride_o + offs, xc * rstd * (1.0 + s) + b)

    @triton.jit
    def _rmsnorm_head_inplace_kernel(
        X, W,
        stride_row,
        D: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, D)
        ptr = X + pid * stride_row + offs
        x = tl.load(ptr).to(tl.float32)
        w = tl.load(W + offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(ptr, x * rstd * w)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _fused_ln_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, out: torch.Tensor, eps: float = 1e-6) -> None:
    global _TRITON_DISABLED
    M, D = x.shape
    if _HAS_TRITON and not _TRITON_DISABLED and _is_pow2(D):
        try:
            _fused_ln_adaln_kernel[(M,)](
                x, scale.reshape(-1), shift.reshape(-1), out,
                x.stride(0), out.stride(0), D=D, eps=eps, num_warps=4,
            )
            return
        except Exception as exc:
            _TRITON_DISABLED = True
            logging.warning("1660BOLT+ Anima: Triton unavailable (%s), using PyTorch norm fallback.", exc)
    out.copy_(F.layer_norm(x, (D,), eps=eps) * (1.0 + scale.reshape(1, D)) + shift.reshape(1, D))


def _rmsnorm_head_inplace(x_2d: torch.Tensor, weight: torch.Tensor, head_dim: int = 128, eps: float = 1e-6) -> None:
    global _TRITON_DISABLED
    if _HAS_TRITON and not _TRITON_DISABLED and _is_pow2(head_dim):
        try:
            _rmsnorm_head_inplace_kernel[(x_2d.numel() // head_dim,)](
                x_2d, weight, head_dim, D=head_dim, eps=eps, num_warps=4,
            )
            return
        except Exception as exc:
            _TRITON_DISABLED = True
            logging.warning("1660BOLT+ Anima: Triton unavailable (%s), using PyTorch norm fallback.", exc)
    x_2d.copy_(F.rms_norm(x_2d.view(-1, head_dim), (head_dim,), weight, eps).view_as(x_2d))


def _is_bolt_int8(linear) -> bool:
    weight = linear.weight
    if (
        not isinstance(weight, QuantizedTensor)
        or weight._layout_cls != "TensorWiseINT8Layout"
        or linear.bias is not None
        or len(linear.weight_function)
        or weight.dtype != torch.float32
        or getattr(linear, "comfy_force_cast_weights", False)
        or getattr(linear, "pre_quant_scale", None) is not None
        or getattr(linear, "comfy_force_forward", False)
        or getattr(linear, "_full_precision_mm", False)
    ):
        return False
    params = weight._params
    return (
        params.convrot
        and params.convrot_groupsize == 256
        and not params.transposed
        and not params.tiled
        and weight.shape[1] % 512 == 0
        and weight.shape[1] <= 8192
    )


class _AnimaScratch:
    def __init__(self, m: int, d: int, dff: int, ctx_m: int, ctx_k: int, heads: int, device):
        self.key = (m, d, dff, ctx_m, ctx_k, heads, device)
        self.m = m
        self.d = d
        self.dff = dff
        self.ctx_m = ctx_m
        self.ctx_k = ctx_k
        self.heads = heads
        self.norm_buf = torch.empty((m, d), dtype=torch.float32, device=device)
        self.x_q = torch.empty((m, d), dtype=torch.int8, device=device)
        self.x_qs = torch.empty(m, dtype=torch.float32, device=device)
        self.q = torch.empty((m, d), dtype=torch.float32, device=device)
        self.k = torch.empty((m, d), dtype=torch.float32, device=device)
        self.v = torch.empty((m, d), dtype=torch.float32, device=device)
        self.q_rot = torch.empty((m, d), dtype=torch.float32, device=device)
        self.k_rot = torch.empty((m, d), dtype=torch.float32, device=device)
        self.attn_out = torch.empty((m, d), dtype=torch.float32, device=device)
        max_n = max(m, ctx_m)
        padded = -(-max_n // 128) * 128
        self.aq_i8 = torch.empty((m, d), dtype=torch.int8, device=device)
        self.ak_i8 = torch.empty((max_n, d), dtype=torch.int8, device=device)
        self.av_i8 = torch.empty((padded, d), dtype=torch.int8, device=device)
        self.aq_s = torch.empty(m * heads, dtype=torch.float32, device=device)
        self.ak_s = torch.empty(max_n * heads, dtype=torch.float32, device=device)
        self.av_s = torch.empty(max_n * heads, dtype=torch.float32, device=device)
        self.ck = torch.empty((ctx_m, d), dtype=torch.float32, device=device)
        self.cv = torch.empty((ctx_m, d), dtype=torch.float32, device=device)
        self.ctx_q = torch.empty((ctx_m, ctx_k), dtype=torch.int8, device=device)
        self.ctx_qs = torch.empty(ctx_m, dtype=torch.float32, device=device)
        self.mlp_h = torch.empty((m, dff), dtype=torch.float32, device=device)
        self.mlp_q = torch.empty((m, dff), dtype=torch.int8, device=device)
        self.mlp_qs = torch.empty((m, 1), dtype=torch.float32, device=device)


# Lightweight caches per diffusion_model id (automatically evicted on model/timestep/prompt change)
_SCRATCH: _AnimaScratch | None = None
_ADALN_CACHE: dict = {"key": None, "values": None}
_KV_CACHE: dict = {"model_id": None, "seen": [], "entries": {}}  # up to 2 entries (cond + uncond)


def clear_caches() -> None:
    global _SCRATCH
    _SCRATCH = None
    _ADALN_CACHE["key"] = None
    _ADALN_CACHE["values"] = None
    _KV_CACHE["model_id"] = None
    _KV_CACHE["seen"].clear()
    _KV_CACHE["entries"].clear()


def outer_sample(executor, *args, **kwargs):
    """What is remembered belongs to one sampler: the next one may bring another LoRA, and the VAE needs the memory."""
    clear_caches()
    try:
        return executor(*args, **kwargs)
    finally:
        clear_caches()


def on_apply_hooks(*_):
    """A LoRA that is switched or changes its strength during sampling changes what was remembered too."""
    clear_caches()


def _get_scratch(m: int, d: int, dff: int, ctx_m: int, ctx_k: int, heads: int, device) -> _AnimaScratch:
    global _SCRATCH
    key = (m, d, dff, ctx_m, ctx_k, heads, device)
    if _SCRATCH is None or _SCRATCH.key != key:
        _SCRATCH = None
        _SCRATCH = _AnimaScratch(m, d, dff, ctx_m, ctx_k, heads, device)
    return _SCRATCH


def _check(err: int, name: str) -> None:
    if err:
        raise RuntimeError(f"1660BOLT+ Anima: CUDA error {err} in {name}")


def _bolt_linear_q(lib, linear, x_q, x_qs, out, stream, gate=None) -> None:
    cops.run_every_op()
    with cops.CastBiasWeightContext(linear, out, offloadable=True, compute_dtype=torch.float32, want_requant=True) as (w, _):
        qdata = w._qdata
        w_scale = ck_cuda._int8_weight_scale_arg(w._params.scale, x_q.device)
        m, k = x_q.shape
        n = qdata.shape[0]
        if gate is not None:
            _check(
                lib.bolt_int8_residual(
                    x_q.data_ptr(), qdata.data_ptr(), x_qs.data_ptr(), w_scale.data_ptr(),
                    gate.data_ptr(), out.data_ptr(), m, n, k, w_scale.numel(), stream,
                ),
                "bolt_int8_residual",
            )
        else:
            _check(
                lib.bolt_int8_gemm(
                    x_q.data_ptr(), qdata.data_ptr(), x_qs.data_ptr(), w_scale.data_ptr(),
                    out.data_ptr(), m, n, k, w_scale.numel(), stream,
                ),
                "bolt_int8_gemm",
            )


def _ctx_fingerprint(ctx_2d: torch.Tensor) -> tuple:
    # Fast, single-sync content fingerprint for crossattn_emb on GPU
    flat = ctx_2d.reshape(-1)
    n = flat.numel()
    vals = torch.stack((flat[0], flat[n // 3], flat[(2 * n) // 3], flat[-1], flat.sum())).tolist()
    return (tuple(ctx_2d.shape), *(round(v, 5) for v in vals))


def can_run_fused(dm, x, timesteps, context, transformer_options) -> bool:
    if comfy.model_management.in_training:
        return False
    if x.shape[0] != 1 or x.dtype != torch.float32 or context.dtype != torch.float32:
        return False
    if timesteps.numel() != 1:  # one time step per video frame
        return False
    if context.shape[0] != 1 or context.shape[1] < 256 or context.shape[2] % 512 != 0:
        return False
    if dm.extra_per_block_abs_pos_emb:
        return False
    patches = transformer_options.get("patches", {})
    if any(k in patches for k in ("post_input", "attn1_patch", "attn2_patch", "mlp_patch")):
        return False
    if transformer_options.get("patches_replace", {}).get("dit"):
        return False
    if not len(dm.blocks):
        return False
    b0 = dm.blocks[0]
    if b0.x_dim % 512 != 0 or b0.x_dim > 8192 or b0.self_attn.head_dim != 128:
        return False
    if any(getattr(ln, "weight", None) is not None for ln in (b0.layer_norm_self_attn, b0.layer_norm_cross_attn, b0.layer_norm_mlp)):
        return False
    if not isinstance(b0.mlp.activation, torch.nn.GELU):
        return False
    # Check that at least one sublayer uses INT8 convrot256
    return any(
        _is_bolt_int8(b.mlp.layer1) and _is_bolt_int8(b.mlp.layer2)
        for b in dm.blocks
    )


def forward_fused(lib, dm, x, timesteps, context, fps=None, padding_mask=None, fast_activation=True, **kwargs):
    orig_x = x
    orig_shape = list(x.shape)
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (dm.patch_temporal, dm.patch_spatial, dm.patch_spatial))
    x_B_T_H_W_D, rope_emb, extra_pos_emb = dm.prepare_embedded_sequence(x, fps=fps, padding_mask=padding_mask)

    if extra_pos_emb is not None or rope_emb is None:
        return dm._forward(orig_x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

    if timesteps.ndim == 1:
        timesteps = timesteps.unsqueeze(1)
    t_emb, adaln_lora = dm.t_embedder[1](dm.t_embedder[0](timesteps).to(x_B_T_H_W_D.dtype))
    t_emb = dm.t_embedding_norm(t_emb)

    rope_emb_full = rope_emb.unsqueeze(1).unsqueeze(0).contiguous()
    B, T, H, W, D = x_B_T_H_W_D.shape
    M = T * H * W
    if B != 1 or M < 256 or rope_emb_full.shape != (1, M, 1, 64, 2, 2):
        return dm._forward(orig_x, timesteps, context, fps=fps, padding_mask=padding_mask, **kwargs)

    if x_B_T_H_W_D.dtype == torch.float16:
        x_B_T_H_W_D = x_B_T_H_W_D.float()

    ctx_m, ctx_k = context.shape[1], context.shape[2]
    heads = dm.blocks[0].self_attn.n_heads
    head_dim = dm.blocks[0].self_attn.head_dim
    dff = dm.blocks[0].mlp.layer1.weight.shape[0]
    device = x_B_T_H_W_D.device
    stream = torch.cuda.current_stream(device).cuda_stream
    transformer_options = kwargs.get("transformer_options", {})

    sc = _get_scratch(M, D, dff, ctx_m, ctx_k, heads, device)
    x_2d = x_B_T_H_W_D.reshape(M, D).contiguous()
    ctx_2d = context[0].contiguous()

    # Timestep AdaLN cache (bit-exact across cond & uncond CFG passes at same timestep!)
    model_id = id(dm)
    t_key = (model_id, float(timesteps.reshape(-1)[0].item()), tuple(t_emb.shape))
    use_adaln_cache = (_ADALN_CACHE["key"] == t_key and _ADALN_CACHE["values"] is not None)
    if not use_adaln_cache:
        adaln_vals = []
    else:
        adaln_vals = _ADALN_CACHE["values"]

    # Cross-attention K/V cache (FP16, up to 2 entries for cond/uncond).
    # Uses a 2-hit promotion filter so timestep-gated connectors (e.g. Anima Semantic Connector v2,
    # where context changes every step) pay ZERO VRAM and ZERO copy overhead, while static
    # context (standard Anima / Cosmos) hits the cache on steps 3..N.
    if _KV_CACHE["model_id"] != model_id:
        _KV_CACHE["model_id"] = model_id
        _KV_CACHE["seen"].clear()
        _KV_CACHE["entries"].clear()
    ctx_fp = _ctx_fingerprint(ctx_2d)
    kv_entry = _KV_CACHE["entries"].get(ctx_fp)
    if kv_entry is None:
        if ctx_fp in _KV_CACHE["seen"]:
            free_mem, _ = torch.cuda.mem_get_info(device)
            est_bytes = len(dm.blocks) * 2 * ctx_m * D * 2
            if free_mem > est_bytes + 600 * 1024 * 1024:
                if len(_KV_CACHE["entries"]) >= 2:
                    _KV_CACHE["entries"].clear()
                kv_entry = {}
                _KV_CACHE["entries"][ctx_fp] = kv_entry
        else:
            _KV_CACHE["seen"].append(ctx_fp)
            if len(_KV_CACHE["seen"]) > 8:
                _KV_CACHE["seen"].pop(0)

    # Quantize context ONCE per forward pass if any block needs cross-attn K/V projections
    ctx_quantized = False
    padded_m = -(-M // 128) * 128
    padded_c = -(-ctx_m // 128) * 128
    inv_sqrt_hd = head_dim ** -0.5
    wrap = ck_cuda._wrap_for_dlpack
    use_fused_gelu = fast_activation and (dff % 256 == 0) and (dff <= ck_cuda._CONVROT_FUSED_MAX_K)
    if use_fused_gelu:
        gelu_code = ck_cuda._input_act_code("gelu_tanh")
        act_weight = ck_cuda._act_weight_arg("gelu_tanh", None, device, torch.float32)

    for idx, block in enumerate(dm.blocks):
        transformer_options["block_index"] = idx

        # AdaLN modulations (reused bit-identically on 2nd CFG pass of same timestep)
        if use_adaln_cache:
            s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_ml, sc_ml, g_ml = adaln_vals[idx]
        else:
            if block.use_adaln_lora:
                s_sa, sc_sa, g_sa = (block.adaln_modulation_self_attn(t_emb) + adaln_lora).chunk(3, dim=-1)
                s_ca, sc_ca, g_ca = (block.adaln_modulation_cross_attn(t_emb) + adaln_lora).chunk(3, dim=-1)
                s_ml, sc_ml, g_ml = (block.adaln_modulation_mlp(t_emb) + adaln_lora).chunk(3, dim=-1)
            else:
                s_sa, sc_sa, g_sa = block.adaln_modulation_self_attn(t_emb).chunk(3, dim=-1)
                s_ca, sc_ca, g_ca = block.adaln_modulation_cross_attn(t_emb).chunk(3, dim=-1)
                s_ml, sc_ml, g_ml = block.adaln_modulation_mlp(t_emb).chunk(3, dim=-1)
            entry = tuple(t.reshape(-1).contiguous() for t in (s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_ml, sc_ml, g_ml))
            s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_ml, sc_ml, g_ml = entry
            adaln_vals.append(entry)

        # ---- 1. SELF-ATTENTION ----
        sa = block.self_attn
        if (
            _is_bolt_int8(sa.q_proj)
            and _is_bolt_int8(sa.k_proj)
            and _is_bolt_int8(sa.v_proj)
            and _is_bolt_int8(sa.output_proj)
        ):
            _fused_ln_adaln(x_2d, sc_sa, s_sa, sc.norm_buf, block.layer_norm_self_attn.eps)
            _check(lib.bolt_quantize_rows(sc.norm_buf.data_ptr(), None, None, None, sc.x_q.data_ptr(), sc.x_qs.data_ptr(), M, D, 0, 0.0, stream), "quantize")
            _bolt_linear_q(lib, sa.q_proj, sc.x_q, sc.x_qs, sc.q, stream)
            _bolt_linear_q(lib, sa.k_proj, sc.x_q, sc.x_qs, sc.k, stream)
            _bolt_linear_q(lib, sa.v_proj, sc.x_q, sc.x_qs, sc.v, stream)

            q_w, _, q_st = cops.cast_bias_weight(sa.q_norm, sc.q, offloadable=True)
            k_w, _, k_st = cops.cast_bias_weight(sa.k_norm, sc.k, offloadable=True)
            _check(lib.bolt_rms_rope(sc.q.data_ptr(), rope_emb_full.data_ptr(), q_w.data_ptr(), sc.q_rot.data_ptr(), M, heads, D, sa.q_norm.eps, stream), "rms_rope")
            _check(lib.bolt_rms_rope(sc.k.data_ptr(), rope_emb_full.data_ptr(), k_w.data_ptr(), sc.k_rot.data_ptr(), M, heads, D, sa.k_norm.eps, stream), "rms_rope")
            cops.uncast_bias_weight(sa.q_norm, q_w, None, q_st)
            cops.uncast_bias_weight(sa.k_norm, k_w, None, k_st)

            _check(
                lib.bolt_attention8(
                    sc.q_rot.data_ptr(), sc.k_rot.data_ptr(), sc.v.data_ptr(),
                    sc.aq_i8.data_ptr(), sc.aq_s.data_ptr(),
                    sc.ak_i8.data_ptr(), sc.ak_s.data_ptr(),
                    sc.av_i8.data_ptr(), sc.av_s.data_ptr(),
                    sc.attn_out.data_ptr(),
                    heads, M, M, padded_m, D, inv_sqrt_hd, stream,
                ),
                "bolt_attention8",
            )
            _check(lib.bolt_quantize_rows(sc.attn_out.data_ptr(), None, None, None, sc.x_q.data_ptr(), sc.x_qs.data_ptr(), M, D, 0, 0.0, stream), "quantize")
            _bolt_linear_q(lib, sa.output_proj, sc.x_q, sc.x_qs, x_2d, stream, gate=g_sa)
        else:
            # Per-sublayer fallback (e.g. LoRA attached to self_attn only!)
            _fused_ln_adaln(x_2d, sc_sa, s_sa, sc.norm_buf, block.layer_norm_self_attn.eps)
            res = sa(sc.norm_buf.unsqueeze(0), None, rope_emb=rope_emb_full, transformer_options=transformer_options)
            x_2d.addcmul_(g_sa, res.reshape(M, D))

        # ---- 2. CROSS-ATTENTION ----
        ca = block.cross_attn
        if (
            _is_bolt_int8(ca.q_proj)
            and _is_bolt_int8(ca.k_proj)
            and _is_bolt_int8(ca.v_proj)
            and _is_bolt_int8(ca.output_proj)
        ):
            _fused_ln_adaln(x_2d, sc_ca, s_ca, sc.norm_buf, block.layer_norm_cross_attn.eps)
            _check(lib.bolt_quantize_rows(sc.norm_buf.data_ptr(), None, None, None, sc.x_q.data_ptr(), sc.x_qs.data_ptr(), M, D, 0, 0.0, stream), "quantize")
            _bolt_linear_q(lib, ca.q_proj, sc.x_q, sc.x_qs, sc.q, stream)
            cq_w, _, cq_st = cops.cast_bias_weight(ca.q_norm, sc.q, offloadable=True)
            _rmsnorm_head_inplace(sc.q, cq_w, head_dim, ca.q_norm.eps)
            cops.uncast_bias_weight(ca.q_norm, cq_w, None, cq_st)

            if kv_entry is not None and idx in kv_entry:
                ck_fp16, cv_fp16 = kv_entry[idx]
                sc.ck.copy_(ck_fp16)
                sc.cv.copy_(cv_fp16)
            else:
                if not ctx_quantized:
                    _check(lib.bolt_quantize_rows(ctx_2d.data_ptr(), None, None, None, sc.ctx_q.data_ptr(), sc.ctx_qs.data_ptr(), ctx_m, ctx_k, 0, 0.0, stream), "quantize_ctx")
                    ctx_quantized = True
                _bolt_linear_q(lib, ca.k_proj, sc.ctx_q, sc.ctx_qs, sc.ck, stream)
                _bolt_linear_q(lib, ca.v_proj, sc.ctx_q, sc.ctx_qs, sc.cv, stream)
                ck_w, _, ck_st = cops.cast_bias_weight(ca.k_norm, sc.ck, offloadable=True)
                _rmsnorm_head_inplace(sc.ck, ck_w, head_dim, ca.k_norm.eps)
                cops.uncast_bias_weight(ca.k_norm, ck_w, None, ck_st)
                if kv_entry is not None:
                    kv_entry[idx] = (sc.ck.to(torch.float16), sc.cv.to(torch.float16))

            _check(
                lib.bolt_attention8(
                    sc.q.data_ptr(), sc.ck.data_ptr(), sc.cv.data_ptr(),
                    sc.aq_i8.data_ptr(), sc.aq_s.data_ptr(),
                    sc.ak_i8.data_ptr(), sc.ak_s.data_ptr(),
                    sc.av_i8.data_ptr(), sc.av_s.data_ptr(),
                    sc.attn_out.data_ptr(),
                    heads, M, ctx_m, padded_c, D, inv_sqrt_hd, stream,
                ),
                "bolt_attention8_cross",
            )
            _check(lib.bolt_quantize_rows(sc.attn_out.data_ptr(), None, None, None, sc.x_q.data_ptr(), sc.x_qs.data_ptr(), M, D, 0, 0.0, stream), "quantize")
            _bolt_linear_q(lib, ca.output_proj, sc.x_q, sc.x_qs, x_2d, stream, gate=g_ca)
        else:
            _fused_ln_adaln(x_2d, sc_ca, s_ca, sc.norm_buf, block.layer_norm_cross_attn.eps)
            res = ca(sc.norm_buf.unsqueeze(0), context, rope_emb=rope_emb_full, transformer_options=transformer_options)
            x_2d.addcmul_(g_ca, res.reshape(M, D))

        # ---- 3. MLP ----
        mlp = block.mlp
        if _is_bolt_int8(mlp.layer1) and _is_bolt_int8(mlp.layer2):
            _fused_ln_adaln(x_2d, sc_ml, s_ml, sc.norm_buf, block.layer_norm_mlp.eps)
            _check(lib.bolt_quantize_rows(sc.norm_buf.data_ptr(), None, None, None, sc.x_q.data_ptr(), sc.x_qs.data_ptr(), M, D, 0, 0.0, stream), "quantize")
            _bolt_linear_q(lib, mlp.layer1, sc.x_q, sc.x_qs, sc.mlp_h, stream)
            if use_fused_gelu:
                ck_cuda._C.quantize_int8_rowwise_convrot64(
                    wrap(sc.mlp_h), wrap(sc.mlp_q), wrap(sc.mlp_qs), 256, False,
                    gelu_code, 0, wrap(act_weight), 0.0, stream,
                )
            else:
                mlp_act = F.gelu(sc.mlp_h)
                _check(lib.bolt_quantize_rows(mlp_act.data_ptr(), None, None, None, sc.mlp_q.data_ptr(), sc.mlp_qs.data_ptr(), M, dff, 0, 0.0, stream), "quantize_mlp")
            _bolt_linear_q(lib, mlp.layer2, sc.mlp_q, sc.mlp_qs, x_2d, stream, gate=g_ml)
        else:
            _fused_ln_adaln(x_2d, sc_ml, s_ml, sc.norm_buf, block.layer_norm_mlp.eps)
            res = mlp(sc.norm_buf.view(B, T, H, W, D))
            x_2d.addcmul_(g_ml, res.reshape(M, D))

    if not use_adaln_cache:
        _ADALN_CACHE["key"] = t_key
        _ADALN_CACHE["values"] = adaln_vals

    x_out = dm.final_layer(x_2d.view(B, T, H, W, D).to(context.dtype), t_emb, adaln_lora_B_T_3D=adaln_lora)
    return dm.unpatchify(x_out)[:, :, :orig_shape[-3], :orig_shape[-2], :orig_shape[-1]]
