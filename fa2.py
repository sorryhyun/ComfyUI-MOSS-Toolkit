"""MOSS-Image's attention on the sm_120 FlashAttention build's fp16-input path, as anima_lora's
``library/moss/model.py`` runs it: every block's attention call with head dim 128 and no mask
goes to ``flash_attn_f16in_func``. ComfyUI's own flash path calls ``flash_attn_func``, which
takes QKᵀ's accumulation from ``FLASH_ATTN_FP16ACC_FWD`` for every call.

``s_acc`` per block follows ``S_ACC_FP32_BLOCKS`` in anima_lora: QKᵀ in two fp16 accumulators in
blocks 0–39 of the 42-block DiT, fp32 in blocks 40 and 41, whose raw logits reach 3,500 and
6,700. A depth outside the table, a wheel without ``s_acc`` or ``FLASH_ATTN_FP16ACC_FWD`` set
leave the wheel's default (fp32 QKᵀ, fp16 PV).

The patch is an ``optimized_attention_override`` in the MODEL's transformer options, so it
works whatever attention ComfyUI was launched with. Calls outside the block loop (the text
embedder, the reference KV pass), masked calls (prompt weights) and other head dims go to the
override it found or to that attention.
"""

import inspect
import logging
import os

logger = logging.getLogger(__name__)

try:
    from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
except ImportError:
    flash_attn_f16in_func = flash_attn_f16in_takes = None

OVERRIDE_KEY = "optimized_attention_override"
# Blocks that keep QKᵀ on fp32 accumulation, by DiT depth (anima_lora's library/moss/model.py).
# A depth that is not a key has not been measured.
S_ACC_FP32_BLOCKS = {42: (40, 41)}


def per_call_s_acc():
    """Whether calls can pick their own QKᵀ accumulation: a wheel with ``s_acc`` and no
    ``FLASH_ATTN_FP16ACC_FWD`` in the environment (it then decides for every call)."""
    return (
        flash_attn_f16in_func is not None
        and "FLASH_ATTN_FP16ACC_FWD" not in os.environ
        and "s_acc" in inspect.signature(flash_attn_f16in_func).parameters
    )


def s_acc_table(num_layers):
    """Per block, its ``s_acc``; ``None`` for the wheel's default."""
    if not per_call_s_acc() or num_layers not in S_ACC_FP32_BLOCKS:
        return None
    return [0 if i in S_ACC_FP32_BLOCKS[num_layers] else 1 for i in range(num_layers)]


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
    options = dict(model.model_options.get("transformer_options", {}))
    previous = options.get(OVERRIDE_KEY)

    def override(func, *args, **kwargs):
        # moss_image attention(): q, k, v as (B, N, H*D), heads; out (B, N, H*D)
        if len(args) == 4 and not kwargs.get("skip_reshape") and not kwargs.get("skip_output_reshape") and kwargs.get("mask") is None:
            block = (kwargs.get("transformer_options") or {}).get("block_index")
            q, k, v, heads = args
            if block is not None:
                b, d = q.shape[0], q.shape[-1] // heads
                q, k, v = (t.view(b, -1, heads, d) for t in (q, k, v))
                if flash_attn_f16in_takes(q, k, v):
                    extra = {}
                    if table is not None and block < len(table):
                        extra["s_acc"] = table[block]
                    out = flash_attn_f16in_func(q, k, v, softmax_scale=kwargs.get("scale"), **extra)
                    return out.flatten(2).to(args[2].dtype)
        if previous is not None:
            return previous(func, *args, **kwargs)
        return func(*args, **kwargs)

    options[OVERRIDE_KEY] = override
    model.model_options["transformer_options"] = options
    if table is None:
        logger.info("MOSS FA2 fp16: QKᵀ on the wheel's default accumulation (%d blocks).", len(dit.layers))
    return True

