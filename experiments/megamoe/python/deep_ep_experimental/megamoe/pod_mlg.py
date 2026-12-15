"""POD MLG decode layout and SHMEM input views. No TileLang or POD runtime."""

import os


def enabled():
    return os.getenv("DEEPEP_MEGAMOE_POD_MLG", "0") == "1"


def pack(weight, scale, shared, first):
    """POD gate/up pairs occupy the same N256 block. Pack each K32 stripe separately."""
    import torch

    e, n, k = (1 if shared else 9), (6144 if first else 7168), (7168 if first else 3072)
    width = 32 if shared else 16
    if weight.shape != (e, n, k if shared else k // 2) or weight.dtype != (
        torch.float8_e4m3fn if shared else torch.uint8
    ):
        raise ValueError("POD MLG requires 9 local FP4 experts and one shared FP8 expert, H7168 I3072")
    return pack_blocks(weight, scale, first, width)


def pack_blocks(weight, scale, first, width):
    import torch

    def blocks(t):
        e, n = t.shape[:2]
        raw = t.contiguous().view(torch.uint8)
        if first:
            raw = raw.reshape(e, 2, n // 256, 128, -1).transpose(1, 2)
        return raw.reshape(e, n // 256, 256, -1)

    w = blocks(weight)
    w = w.reshape(*w.shape[:3], -1, width).transpose(2, 3).contiguous()
    s = blocks(scale)
    if width == 16:
        # AIV0 expands E2M1 as E4M3 / 64. Compensate with six exponent bits once.
        if not ((s <= 248) | (s == 255)).all().item():
            raise ValueError("MLG FP4 E8M0 exponent must be 0 through 248 or 255")
        s = torch.where(s == 255, s, s + 6)
    return w, s.contiguous().view(torch.int16).transpose(2, 3).contiguous()


def initialize(b, ext, address):
    from .validation import collective_check

    error = None
    try:
        runtime = b._runtime
        plan = ext.PodMlgPlan(b.x, address, runtime.native.capacity, runtime.rank)
        b._mlg_inputs = tuple(plan.inputs())
        b.x, b.x_sf, b.topk_idx, b.topk_weights = b._mlg_inputs
        b._plan, b._plan_bs = plan, 96
    except Exception as failure:
        error = str(failure)
    collective_check(b.group, "MLG SHMEM views", error)
    runtime.barrier()


def forward(b, x, ids, weights, pairs, y, stats, clamp, timer):
    import torch

    if not isinstance(x, tuple) or len(x) != 2 or any(not isinstance(p, tuple) or len(p) != 2 for p in pairs):
        raise ValueError("MLG needs buffered MXFP8 inputs and all four transformed pairs")
    tensors = [p[0] for p in pairs] + [p[1] for p in pairs]
    with b._lock:
        b._runtime.ensure_alive()
        b._runtime.use_bf16_caller_stream()
        for src, dst in zip((*x, ids, weights), b._mlg_inputs):
            if (src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device
                    or not src.is_contiguous() or src.data_ptr() != dst.data_ptr()):
                raise ValueError("Write inputs in-place into the BS96 MLG SymmBuffer views with copy_")
        if any(t.requires_grad for t in (*tensors, y, weights)):
            raise ValueError("MLG is inference-only")
        if y.untyped_storage().data_ptr() in {t.untyped_storage().data_ptr() for t in (*tensors, *b._mlg_inputs)}:
            raise ValueError("MLG output must not alias inputs")
        b._plan.forward(y, tensors, stats, clamp, timer)
        b._mlg_launched = True
    return y
