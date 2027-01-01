"""SM121 BF16 activations, project NVFP4 experts. No intermediate gate/up tensor."""

import torch
import triton
import triton.language as tl
from magi2_gb10.runtime.unpack_sm121 import unpack
from magi2_gb10.runtime.p0_route import _gather
import torch.nn.functional as F
from collections import defaultdict


@triton.jit
def _group_rows(Ends, tile, M: tl.constexpr):
    lanes = tl.arange(0, 8)
    high = tl.load(Ends + lanes)
    low = tl.load(Ends + lanes - 1, lanes > 0, 0)
    cumulative = tl.cumsum(tl.cdiv(high - low, M), 0)
    e = tl.sum((tile >= cumulative).to(tl.int32), 0)
    prev = tl.sum(tl.where(lanes == e - 1, cumulative, 0), 0)
    start = tl.sum(tl.where(lanes == e, low, 0), 0)
    limit = tl.sum(tl.where(lanes == e, high, 0), 0)
    return e, start + (tile - prev) * M, limit


@triton.jit
def _fused_gu_sw_kernel(
    X,
    W,
    Ends,
    O,
    IDX,
    STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    pid = tl.program_id(0)
    e, base, hi = _group_rows(Ends, pid // (2048 // BN), BM)
    if e >= 8:
        return
    m = base + tl.arange(0, BM)
    n = (pid % (2048 // BN)) * BN + tl.arange(0, BN)
    if INDIRECT:
        rows = tl.load(IDX + m, mask=m < hi, other=0).to(tl.int32) // 8
    else:
        rows = m
    gw = W + e * 4096 * 512
    g = tl.zeros((BM, BN), tl.float32)
    u = tl.zeros((BM, BN), tl.float32)
    for it in range(512 // BK):
        k = it * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * STRIDE + k[None, :], m[:, None] < hi, 0.0)
        ptr = gw + n[:, None] * 512 + k[None, :]
        gate = tl.load(ptr)
        up = tl.load(ptr + 2048 * 512)
        g = tl.dot(x, tl.trans(gate), g)
        u = tl.dot(x, tl.trans(up), u)
    # The baseline grouped products are rounded to BF16 before the FP32 pointwise operation.
    g = tl.minimum(g.to(tl.bfloat16).to(tl.float32), 7.0)
    u = tl.minimum(7.0, tl.maximum(-7.0, u.to(tl.bfloat16).to(tl.float32)))
    tl.store(
        O + m[:, None] * 2048 + n[None, :],
        g * tl.sigmoid(g * 1.702) * (u + 1.0),
        m[:, None] < hi,
    )


@triton.jit
def _fused_down_kernel(X, W, Ends, Y, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    e, base, hi = _group_rows(Ends, pid // (512 // BN), BM)
    if e >= 8:
        return
    m = base + tl.arange(0, BM)
    n = (pid % (512 // BN)) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for it in range(2048 // BK):
        k = it * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * 2048 + k[None, :], m[:, None] < hi, 0.0)
        b = tl.load(W + (e * 512 + n[:, None]) * 2048 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + m[:, None] * 512 + n[None, :], acc, m[:, None] < hi)


def bmm_route(m, x, direct=True):
    h = m.local_heads
    n = m.num_experts
    lo = m.head_start * n if m.router.weight.shape[0] != h * n else 0
    weight = m.router.weight[lo : lo + h * n].view(h, n, 512)
    if not (weight.dtype == torch.float32 and m.top_k == 8 and not torch.backends.cuda.matmul.allow_tf32):
        raise ValueError('p0_route_fused: weight.dtype == torch.float32 and m.top_k == 8 and not torch.backends.cuda.matmul.allow_tf32')
    # Convert and transpose once without materializing an intermediate FP32 slab.
    inputs = (
        x.transpose(0, 1).to(dtype=torch.float32, memory_format=torch.contiguous_format)
        if direct
        else x.transpose(0, 1).float().contiguous()
    )
    scores = torch.bmm(inputs, weight.transpose(1, 2)).sigmoid_()
    del inputs
    bias = m.router.expert_bias[lo : lo + h * n].view(h, 1, n)
    ids = (scores + bias).topk(8, dim=-1).indices
    return F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * m.route_scale, ids


def decode(w, offset, buf, lut):
    sl = slice(offset, offset + 8)
    q = w.nvfp4_weight[sl]
    return unpack(
        q,
        w.nvfp4_scales[sl],
        w.nvfp4_global_scale[sl],
        lut,
        buf[: q.numel() * 2].view(8, q.size(1), -1),
    )


class Breakdown:
    def __init__(self):
        self.spans = []
        self.counts = defaultdict(int)

    def mark(self, key):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        if key:
            self.spans.append((key, self.last, end))
        self.last = end

    def result(self):
        torch.cuda.synchronize()
        spans = defaultdict(float)
        for key, b, e in self.spans:
            spans[key] += b.elapsed_time(e)
        return dict(ms=dict(spans), counts=dict(self.counts))


def routing(
    m,
    x,
    lut,
    indirect=False,
    profile=None,
    block_s=None,
    cap=65536,
    schedule="k32wide",
    reuse_heads=False,
):
    """Reuse one group's weights for all microbatches. Bound the sorted output by block_s."""
    S, H, D = x.shape
    if not (H == 4 and D == 512 and x.dtype == torch.bfloat16 and m.num_experts == 256 and m.top_k == 8):
        raise ValueError('p0_route_fused: H == 4 and D == 512 and x.dtype == torch.bfloat16 and m.num_experts == 256 and m.top_k == 8')
    if not (S > 0 and x.stride(-1) == 1 and cap > 0):
        raise ValueError('p0_route_fused: S > 0 and x.stride(-1) == 1 and cap > 0')
    block_s = block_s or min(S, 200000)
    if not (0 < block_s <= 200000):
        raise ValueError('p0_route_fused: 0 < block_s <= 200000')
    if schedule not in ("initial", "k32", "k32wide"):
        raise ValueError("Bad tile schedule")
    fast = schedule != "initial"
    wide = schedule == "k32wide"
    down_m = 128 if wide else 64
    mark = profile.mark if profile else None
    if mark:
        mark(None)
    # cx7_ring returns a private receive buffer. Gather overwrites only the
    # head whose routed inputs have all been consumed on the same CUDA stream.
    if reuse_heads and (not x.is_contiguous() or torch.is_grad_enabled()):
        raise RuntimeError("Only a contiguous inference receive buffer may be consumed")
    result = x if reuse_heads else torch.empty_like(x, memory_format=torch.contiguous_format)
    gatebuf = x.new_empty(8 * 4096 * 512)
    downbuf = x.new_empty(8 * 512 * 2048)
    hidden = x.new_empty((min(S * 8, cap), 2048))
    rows = None if indirect else x.new_empty((min(S * 8, cap), 512))
    for base in range(0, S, block_s):
        block = x[base : base + block_s]
        if getattr(m, "router_kind", "base") == "ieee":
            from magi2_gb10.runtime.router_ieee import fma, finish

            if not block.is_contiguous() or m.local_heads != 4:
                raise ValueError("IEEE routing requires contiguous EP4 activations")
            raw = fma(block, m.router.weight.view(4, 256, 512), (128, 128, 16, 8, 2, 0))
            probs, ids = finish(m, raw, m.router_tile)
            del raw
        else:
            probs, ids = bmm_route(m, block, direct=fast)
        if mark:
            mark("router")
        flat = ids.view(H, -1)
        order = torch.argsort(flat, dim=1, stable=True)
        inv = torch.empty_like(order)
        inv.scatter_(1, order, torch.arange(order.size(1), device=x.device).expand_as(order))
        count = torch.zeros(H, 256, device=x.device, dtype=torch.int32)
        count.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
        ends = count.cumsum(1, dtype=torch.int32)
        bounds = ends[:, 7::8].tolist()
        del ids, flat, count
        y = x.new_empty((len(block) * 8, 512))
        if mark:
            profile.counts["blocks"] += 1
            profile.counts["max_y_bytes"] = max(profile.counts["max_y_bytes"], y.nbytes)
            mark("sort")
        for h in range(H):
            lo = 0
            for group, hi in enumerate(bounds[h]):
                if hi == lo:
                    continue
                off = h * 256 + group * 8
                gu = decode(m.W_gate_up, off, gatebuf, lut)
                down = decode(m.W_down, off, downbuf, lut)
                if mark:
                    profile.counts["experts_unpacked"] += 8
                    profile.counts["max_group_rows"] = max(profile.counts["max_group_rows"], hi - lo)
                    mark("unpack")
                for a in range(lo, hi, cap):
                    b = min(hi, a + cap)
                    n = b - a
                    idx = order[h, a:b]
                    offs = (ends[h, group * 8 : group * 8 + 8] - a).clamp_(0, n)
                    if indirect:
                        feed = block[:, h]
                    else:
                        torch.index_select(block[:, h], 0, idx // 8, out=rows[:n])
                        feed = rows
                    if mark:
                        profile.counts["groups_launched"] += 1
                        mark("pack")
                    _fused_gu_sw_kernel[((triton.cdiv(n, 128) + 7) * 32,)](
                        feed,
                        gu,
                        offs,
                        hidden,
                        idx,
                        feed.stride(0),
                        128,
                        64,
                        32 if fast else 64,
                        indirect,
                        num_warps=4,
                        num_stages=3 if fast else 2,
                    )
                    if mark:
                        mark("gate_up_sw")
                    _fused_down_kernel[((triton.cdiv(n, down_m) + 7) * 4,)](
                        hidden,
                        down,
                        offs,
                        y[a:b],
                        down_m,
                        128,
                        64,
                        num_warps=4,
                        num_stages=2 if wide else 3,
                    )
                    if mark:
                        mark("down")
                lo = hi
            if not (lo == len(y)):
                raise ValueError('p0_route_fused: lo == len(y)')
            _gather[(len(block),)](y, inv[h], probs[h], result[base:, h], H)
            if mark:
                mark("gather")
        del y, inv, probs, order
    return result
