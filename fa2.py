"""MOSS-Image's attention on the sm_120 FlashAttention build's fp16-input path, as anima_lora's
``library/moss/model.py`` runs it: every block's attention call with head dim 128 goes to
``flash_attn_f16in_func``. ComfyUI's own flash path calls ``flash_attn_func``, which takes QKᵀ's
accumulation from ``FLASH_ATTN_FP16ACC_FWD`` for every call.

``s_acc`` per block follows ``S_ACC_FP32_BLOCKS`` in anima_lora: QKᵀ in two fp16 accumulators in
blocks 0–24 of the 42-block DiT, fp32 in blocks 25–41, whose logits grow with depth (two fp16
accumulators read 1.2x stock FlashAttention's error on the output in blocks 25–39 and 3.6x in
block 41). A depth outside the table, a wheel without ``s_acc`` or ``FLASH_ATTN_FP16ACC_FWD`` set
leave the wheel's default (fp32 QKᵀ, fp16 PV). The running block's mode reaches the calls
through hooks on the blocks and a module global (``_S_ACC``), not
``transformer_options['block_index']``, which a compiled block would guard on and recompile
for every block; the global is guarded by its value, so the blocks share one graph per mode.

A text-key bias (``context_attention_bias``: prompt weights, MOSS-TARD's engram bias) reaches the
blocks as an additive mask over the keys, which FlashAttention does not take. The bias touches a
few text keys only, so the blocks run FlashAttention without it and add it after: with ``O`` and
``lse`` the unbiased output and log-sum-exp of query ``i``, and ``s_ij`` its logit on a biased
key ``j``,

    c_ij  = exp(s_ij − lse_i) · (exp(b_j) − 1)
    out_i = (O_i + Σ_j c_ij v_j) / (1 + Σ_j c_ij)

which is the biased softmax. A ``DIFFUSION_MODEL`` wrapper finds the biased keys once per forward,
outside the compiled blocks; a bias that is not finite (a binary mask) leaves the call to
ComfyUI's attention.

The patch is an ``optimized_attention_override`` in the MODEL's transformer options, so it
works whatever attention ComfyUI was launched with. Calls outside the block loop (the text
embedder, the reference KV pass) and other head dims go to the override it found or to that
attention; a masked or fp32 one among them (the fp32 stream's text embedder) goes to SDPA when
there is no earlier override.
"""

import inspect
import logging
import os

import comfy.patcher_extension
import torch

logger = logging.getLogger(__name__)

try:
    from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
except ImportError:
    flash_attn_f16in_func = flash_attn_f16in_takes = None
try:
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward_f16in as forward_f16in
except ImportError:
    forward_f16in = None

OVERRIDE_KEY = "optimized_attention_override"
WRAPPER_KEY = "moss_toolkit_fa2_bias"
# transformer_options entry: the joint-sequence indices of the keys a text bias touches.
BIAS_COLS_KEY = "moss_fa2_bias_cols"
# Blocks that keep QKᵀ on fp32 accumulation, by DiT depth (anima_lora's library/moss/model.py).
# A depth that is not a key has not been measured.
S_ACC_FP32_BLOCKS = {42: tuple(range(25, 42))}


def per_call_s_acc():
    """Whether calls can pick their own QKᵀ accumulation: a wheel with ``s_acc`` and no
    ``FLASH_ATTN_FP16ACC_FWD`` in the environment (it then decides for every call)."""
    return (
        flash_attn_f16in_func is not None
        and "FLASH_ATTN_FP16ACC_FWD" not in os.environ
        and "s_acc" in inspect.signature(flash_attn_f16in_func).parameters
    )


# The running block's ``s_acc``: None outside the block loop, -1 for the wheel's default.
_S_ACC = None
BLOCK_ATTR = "moss_toolkit_fa2_s_acc"
MARK_KEY = "moss_toolkit_fa2_s_acc"


def _enter_block(block, args, kwargs):
    # the reference KV pass (``preprocess_refs``, ``kv_out=``) is outside the block loop
    global _S_ACC
    _S_ACC = getattr(block, BLOCK_ATTR) if kwargs.get("kv_out") is None else None


def _leave_block(block, args, output):
    global _S_ACC
    _S_ACC = None


def mark_blocks(dit, table):
    """Writes each block's ``s_acc`` on it (-1 where ``table`` is None) and, once per block, the
    hooks that make it the running one during the block's forward. They stay on the DiT, which
    the MODEL's clones share; without this override nothing reads what the hooks set."""
    if getattr(dit, BLOCK_ATTR, False) == (table,):
        return
    for i, block in enumerate(dit.layers):
        hooked = hasattr(block, BLOCK_ATTR)
        setattr(block, BLOCK_ATTR, -1 if table is None else table[i])
        if not hooked:
            block.register_forward_pre_hook(_enter_block, with_kwargs=True)
            block.register_forward_hook(_leave_block, always_call=True)
    setattr(dit, BLOCK_ATTR, (table,))


def mark_wrapper(table):
    """``DIFFUSION_MODEL`` wrapper that marks the DiT it runs on: a compiled MODEL can run a
    non-dynamic delegate, which is another DiT than the one this patch saw."""

    def wrapper(executor, *args, **kwargs):
        mark_blocks(executor.class_obj, table)
        return executor(*args, **kwargs)

    return wrapper


def s_acc_table(num_layers):
    """Per block, its ``s_acc``; ``None`` for the wheel's default."""
    if not per_call_s_acc() or num_layers not in S_ACC_FP32_BLOCKS:
        return None
    return [0 if i in S_ACC_FP32_BLOCKS[num_layers] else 1 for i in range(num_layers)]


def bias_cols(bias, image_tokens):
    """The joint-sequence indices of the text keys ``bias`` (``(B, S)``) is non-zero on in some
    row, the image's ``image_tokens`` keys first; ``None`` if a value is not finite."""
    bias = bias.reshape(bias.shape[0], -1)
    if not torch.isfinite(bias).all():
        return None
    return (bias != 0).any(0).nonzero().squeeze(1) + image_tokens


def biased_attention(q, k, v, bias, cols, scale, s_acc=-1):
    """Attention of ``q``, ``k``, ``v`` (``(B, N, H, 128)``) with ``bias`` (``(B or 1, N_k)``)
    added to the logits of keys ``cols`` (zero on every other key); bf16 ``(B, N, H, 128)``."""
    q, k, v = (t.to(torch.float16) for t in (q, k, v))
    out, lse, _ = forward_f16in(q, k, v, scale, s_acc)
    if cols.numel() == 0:
        return out
    weight = torch.expm1(bias.reshape(bias.shape[0], -1)[:, cols].float())  # (B, P)
    logits = torch.einsum("bnhd,bphd->bhnp", q.float(), k[:, cols].float()) * scale
    c = torch.exp(logits - lse.unsqueeze(-1)) * weight[:, None, None, :]
    num = out.float() + torch.einsum("bhnp,bphd->bnhd", c, v[:, cols].float())
    return (num / (1 + c.sum(-1)).transpose(1, 2).unsqueeze(-1)).to(out.dtype)


def bias_wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
    """``DIFFUSION_MODEL`` wrapper: puts the biased keys' indices in the transformer options."""
    bias = kwargs.get("context_attention_bias")
    if bias is not None:
        cols = bias_cols(bias, x.shape[-2] * x.shape[-1])
        if cols is not None:
            transformer_options = {**transformer_options, BIAS_COLS_KEY: cols.to(x.device)}
    return executor(x, timestep, context, transformer_options, **kwargs)


def fa2_fp16_(model):
    """Installs the override on ``model``, a patcher already cloned for this node. Returns
    whether it did."""
    if flash_attn_f16in_func is None:
        logger.info("MOSS FA2 fp16: no flash_attn_f16in_func (the sm_120 build), attention left as launched.")
        return False
    dit = model.get_model_object("diffusion_model")
    if not all(hasattr(dit, name) for name in ("layers", "video_embedder", "text_embedder")):
        logger.warning("MOSS FA2 fp16: not a MOSS-Image DiT, leaving this model as it is.")
        return False
    table = s_acc_table(len(dit.layers))
    model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MARK_KEY)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MARK_KEY, mark_wrapper(table))
    options = dict(model.model_options.get("transformer_options", {}))
    previous = options.get(OVERRIDE_KEY)

    def override(func, *args, **kwargs):
        # moss_image attention(): q, k, v as (B, N, H*D), heads; out (B, N, H*D)
        mask = kwargs.get("mask")
        if len(args) == 4 and not kwargs.get("skip_reshape") and not kwargs.get("skip_output_reshape"):
            t_options = kwargs.get("transformer_options") or {}
            s_acc = _S_ACC
            cols = t_options.get(BIAS_COLS_KEY)
            q, k, v, heads = args
            if s_acc is not None and (mask is None or (cols is not None and forward_f16in is not None
                                                       and mask.shape[-1] == k.shape[1])):
                b, d = q.shape[0], q.shape[-1] // heads
                q, k, v = (t.view(b, -1, heads, d) for t in (q, k, v))
                if flash_attn_f16in_takes(q, k, v):
                    if mask is None:
                        extra = {} if s_acc < 0 else {"s_acc": s_acc}
                        out = flash_attn_f16in_func(q, k, v, softmax_scale=kwargs.get("scale"), **extra)
                    else:
                        scale = kwargs.get("scale") or d ** -0.5
                        out = biased_attention(q, k, v, mask, cols, scale, s_acc)
                    return out.flatten(2).to(args[2].dtype)
        if previous is not None:
            return previous(func, *args, **kwargs)
        if mask is not None or (args and args[0].dtype not in (torch.float16, torch.bfloat16)):
            # ComfyUI's flash attention refuses a mask and fp32 (the fp32 stream's text
            # embedder) and logs every call before SDPA; this override comes before the
            # stream's own SDPA switch (``comfy_attention.function``)
            from comfy.ldm.modules.attention import attention_pytorch

            return attention_pytorch(*args, **kwargs)
        return func(*args, **kwargs)

    options[OVERRIDE_KEY] = override
    model.model_options["transformer_options"] = options
    if forward_f16in is not None:
        model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, bias_wrapper)
    if table is None:
        logger.info("MOSS FA2 fp16: QKᵀ on the wheel's default accumulation (%d blocks).", len(dit.layers))
    return True


class MOSSFA2FP16:
    """The Loader's ``fa2_fp16`` as a MODEL patch, for a MODEL from any ComfyUI loader."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "MOSS-Image"
    DESCRIPTION = (
        "Runs the MOSS-Image blocks' attention on the RTX 50-series FlashAttention build "
        "(flash_attn_f16in_func), prompt weights and engram biases included. Without that "
        "build it does nothing."
    )

    def patch(self, model):
        model = model.clone()
        fa2_fp16_(model)
        return (model,)


NODE_CLASS_MAPPINGS = {"MOSSFA2FP16": MOSSFA2FP16}
NODE_DISPLAY_NAME_MAPPINGS = {"MOSSFA2FP16": "MOSS-Image FA2 fp16"}
