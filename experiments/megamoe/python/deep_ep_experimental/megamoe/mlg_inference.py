"""MLG inference helpers. No device initialization on import.

The kernel API and original package exports stay unchanged. The model supplies
real local ND experts in local_expert_ids() order, before any tiling.
"""
from dataclasses import dataclass
from . import api
from .validation import check_routing, collective_check

EP = (8, 16, 32, 64, 128)
PRECISIONS = {"A8W4": "fp8xfp4", "A8W8": "fp8xfp8"}


@dataclass(frozen=True)
class ExpertLayout:
    ep: int
    experts: int = 576

    def __post_init__(self):
        if type(self.ep) is not int or self.ep not in EP:
            raise ValueError("EP must be 8, 16, 32, 64 or 128")
        if type(self.experts) is not int or not self.ep <= self.experts <= self.ep * 128:
            raise ValueError("Expected between 1 and 128 physical expert slots per rank")

    @property
    def slots(self):
        return (self.experts + self.ep - 1) // self.ep

    @property
    def physical_experts(self):
        return self.slots * self.ep

    def local_expert_ids(self, rank):
        if type(rank) is not int or not 0 <= rank < self.ep:
            raise ValueError("Invalid EP rank")
        # Spread extra experts over nodes, then across local ranks.
        node, lane = divmod(rank, 8)
        per_node, rem = divmod(self.experts, self.ep // 8)
        first = node * per_node + min(rem, node)
        n, extra = divmod(per_node + int(node < rem), 8)
        start = first + lane * n + min(lane, extra)
        return tuple(range(start, start + n + int(lane < extra)))

    def physical_ids(self):
        lut = [-1] * self.experts
        for rank in range(self.ep):
            for slot, expert in enumerate(self.local_expert_ids(rank)):
                lut[expert] = rank * self.slots + slot
        return tuple(lut)

    def pad_pair(self, rank, pair):
        """Append unreachable zero experts to raw, unformatted weight/scale tensors."""
        import torch
        count = len(self.local_expert_ids(rank))
        weight, scale = pair
        if weight.ndim != 3 or scale.ndim != 4 or weight.shape[0] != count or scale.shape[0] != count:
            raise ValueError("Load raw local ND weights and E8M0 scales in local_expert_ids order")
        if scale.dtype != torch.float8_e8m0fnu or scale.shape[-1] != 2:
            raise TypeError("Expected E8M0 [local,N,K/64,2]")
        if self.slots == count:
            return weight, scale

        def padded(t, fill):
            if t.element_size() != 1:
                raise TypeError("Expected byte-sized raw data")
            data = t.contiguous().view(torch.uint8)
            tail = data.new_full((self.slots - count, *data.shape[1:]), fill)
            return torch.cat((data, tail), dim=0).view(t.dtype)

        return padded(weight, 0), padded(scale, 127)


def chunk_sizes(bs, capacity):
    if type(bs) is not int or type(capacity) is not int or bs <= 0 or not 1 <= capacity <= 65536:
        raise ValueError("Use positive integer BS and a capacity in [1,65536]")
    q, r = divmod(bs, capacity)
    return (capacity,) * q + ((r,) if r else ())


@dataclass(frozen=True)
class Layer:
    precision: str
    routed: tuple
    shared: tuple
    layout: ExpertLayout
    rank: int


class MlgInference:
    """One collective instance per precision. Use equal, nonempty padded BS across ranks."""

    def __init__(self, group, precision, *, capacity=256, experts=576, hidden=7168,
                 intermediate=3072, topk=8, preweight=False, clamp=7.0):
        import torch
        import math
        self.layout = ExpertLayout(group.size(), experts)
        self.rank = group.rank()
        self.precision = precision
        self.capacity = capacity
        self.clamp = float(clamp)
        self.hidden, self.topk = hidden, topk
        self.intermediate = intermediate
        if precision not in PRECISIONS or not math.isfinite(self.clamp) or self.clamp <= 0:
            raise ValueError("Use A8W4 or A8W8 with a positive finite soft clamp")
        if preweight and (precision != "A8W4" or topk > 8):
            raise ValueError("Pre-quantization weighting requires A8W4 and TopK <= 8")
        chunk_sizes(1, capacity)
        self.buffer = api.SymmBuffer(
            group, self.layout.physical_experts, capacity, topk, hidden, intermediate,
            num_shared_experts=1, mma_type=PRECISIONS[precision], activation="swiglu_soft_clamp",
            ranks_per_node=8, route_weight_before_quant=preweight)
        self._lookup = None
        if self.layout.physical_experts != experts:
            self._lookup = torch.tensor(self.layout.physical_ids(), device=self.buffer.x.device, dtype=torch.int32)

    def prepare(self, bs):
        for n in dict.fromkeys(chunk_sizes(bs, self.capacity)):
            self.buffer.prepare(n)

    def prepare_layer(self, l1, l2, shared_l1, shared_l2):
        import torch
        local = len(self.layout.local_expert_ids(self.rank))
        for a, b, shared in ((l1, l2, False), (shared_l1, shared_l2, True)):
            for (w, sf), n, k in ((a, 2*self.intermediate, self.hidden),
                                  (b, self.hidden, self.intermediate)):
                count = 1 if shared else local
                fp4 = not shared and self.precision == "A8W4"
                if w.dtype not in ((torch.int8, torch.uint8) if fp4 else (torch.float8_e4m3fn,)):
                    raise TypeError("Wrong routed/shared weight dtype")
                if tuple(w.shape) != (count, n, k//2 if fp4 else k):
                    raise ValueError("Invalid ND weight shape")
                if sf.dtype != torch.float8_e8m0fnu or tuple(sf.shape) != (count, n, k//64, 2):
                    raise ValueError("Invalid E8M0 scale shape")
        # Tag the prepared GMM1 handle only. The panel cache dies with the
        # layer and never aliases the cache of another layer on this buffer.
        ll = getattr(self.buffer, "uses_ll", False)
        routed = api.transform_weights_for_mega_moe(
            self.layout.pad_pair(self.rank, l1), self.layout.pad_pair(self.rank, l2),
            activation="swiglu_soft_clamp", layout="tiled" if ll else "auto", keep_planar=not ll)
        if ll:
            from types import SimpleNamespace
            routed[0]._mlg_panel_cache = SimpleNamespace(num_shared_experts=1)
        shared = api.transform_weights_for_mega_moe(
            shared_l1, shared_l2, activation="swiglu_soft_clamp", shared=True)
        return Layer(self.precision, routed, shared, self.layout, self.rank)

    def forward(self, layer, x, x_sf, ids, gates, *, check=False, padded_bs=None):
        """MXFP8 input, logical int32 IDs, FP32 gates. check=True synchronizes outside capture."""
        import torch
        b = self.buffer
        if (layer.precision, layer.layout, layer.rank) != (self.precision, self.layout, self.rank):
            raise ValueError("Layer does not match this EP rank and precision")
        bs = x.shape[0]
        total = bs if padded_bs is None else padded_bs
        if type(total) is not int or total < bs:
            raise ValueError("padded_bs must cover the local input")
        sizes = chunk_sizes(total, self.capacity)
        for t, shape, dtype in ((x, (bs,self.hidden),torch.float8_e4m3fn),
                                (x_sf, (bs,self.hidden//32),torch.float8_e8m0fnu),
                                (ids, (bs,self.topk),torch.int32), (gates, (bs,self.topk),torch.float32)):
            if tuple(t.shape) != shape or t.device != b.x.device or t.dtype != dtype:
                raise ValueError(f"Expected {shape}, {dtype} on {b.x.device}")
        if check:
            problem = None
            try:
                check_routing(ids.cpu().tolist(), gates.cpu().tolist(), self.layout.experts, self.topk)
            except Exception as exc:
                problem = str(exc)
            collective_check(b.group, "MLG logical routes", problem, total)
        y = torch.empty((total,self.hidden), dtype=torch.bfloat16, device=x.device)
        start = 0
        for n in sizes:
            pos = slice(start, start+n)
            valid = max(0, min(n, bs - start))
            if valid < n:
                b.x[valid:n].view(torch.uint8).zero_()
                b.x_sf[valid:n].view(torch.uint8).fill_(127)
                pad_ids = (self._lookup[:self.topk] if self._lookup is not None else
                           torch.arange(self.topk, device=x.device, dtype=torch.int32))
                b.topk_idx[valid:n].copy_(pad_ids.expand(n-valid, -1))
                b.topk_weights[valid:n].zero_()
            routed_ids = ids[pos]
            if self._lookup is not None and valid:
                routed_ids = self._lookup.index_select(0, routed_ids.reshape(-1).long()).reshape(valid, self.topk)
            if valid:
                b.topk_idx[:valid].copy_(routed_ids)
                b.topk_weights[:valid].copy_(gates[pos])
                b.x[:valid].copy_(x[pos])
                b.x_sf[:valid].copy_(x_sf[pos])
            api.fp8_fp4_mega_moe(y[pos], *layer.routed, b, *layer.shared,
                                activation="swiglu_soft_clamp", activation_clamp=self.clamp)
            start += n
        return y[:bs]

    def destroy(self):
        self.buffer.destroy()
