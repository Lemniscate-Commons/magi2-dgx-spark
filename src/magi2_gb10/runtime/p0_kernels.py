"""CUDA inference-only kernels for four-stream MAGI. No model state changes."""

import os
import torch
import triton
import triton.language as tl


@triton.jit
def _sw(X, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    j = (i // N) * (2 * N) + i % N
    g = tl.minimum(tl.load(X + j).to(tl.float32), 7.0)
    u = tl.maximum(-7.0, tl.minimum(7.0, tl.load(X + j + N).to(tl.float32)))
    tl.store(Y + i, g * tl.sigmoid(1.702 * g) * (u + 1.0))


def sw(x, out=None):
    n = x.shape[1] // 2
    assert x.is_contiguous() and n % 512 == 0
    if out is None:
        out = x.new_empty((len(x), n))
    _sw[(out.numel() // 512,)](x, out, n, 512)
    return out


@triton.jit
def _sink(H, R, P):
    t = tl.program_id(0) * 4 + tl.arange(0, 4)
    i = tl.arange(0, 4)
    j = tl.arange(0, 4)
    o = t[:, None, None] * 16 + i[None, :, None] * 4 + j[None, None, :]
    a = tl.load(H + o + t[:, None, None] * 8 + 8)
    a = tl.exp(a - tl.max(a, 2)[:, :, None])
    a = a / tl.sum(a, 2)[:, :, None] + 1.0e-12
    for k in range(20):
        a = a / (tl.sum(a, 1)[:, None, :] + 1.0e-12)
        a = a / (tl.sum(a, 2)[:, :, None] + 1.0e-12)
    tl.store(R + o, a)
    b = tl.arange(0, 8)
    tl.store(
        P + t[:, None] * 8 + b[None, :],
        tl.sigmoid(tl.load(H + t[:, None] * 24 + b[None, :])) * tl.where(b[None, :] >= 4, 2.0, 1.0),
    )


@triton.jit
def _mix(S, P, R, X, D: tl.constexpr, POST: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * B + tl.arange(0, B)
    base = S + t * 4 * D + j
    a = tl.load(base).to(tl.float32)
    b = tl.load(base + D).to(tl.float32)
    c = tl.load(base + 2 * D).to(tl.float32)
    d = tl.load(base + 3 * D).to(tl.float32)
    if POST:
        out = tl.load(X + t * D + j).to(tl.float32)
        for k in tl.static_range(4):
            ptr = R + t * 16 + k * 4
            val = (
                a * tl.load(ptr).to(tl.float32)
                + b * tl.load(ptr + 1).to(tl.float32)
                + c * tl.load(ptr + 2).to(tl.float32)
                + d * tl.load(ptr + 3).to(tl.float32)
            )
            tl.store(base + k * D, val + out * tl.load(P + t * 8 + 4 + k).to(tl.float32))
    else:
        p = P + t * 8
        val = (
            a * tl.load(p).to(tl.float32)
            + b * tl.load(p + 1).to(tl.float32)
            + c * tl.load(p + 2).to(tl.float32)
            + d * tl.load(p + 3).to(tl.float32)
        )
        tl.store(X + t * D + j, val)


@triton.jit
def _norm(S, Y, D: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, B)
    x = tl.load(S + t * D + j, j < D, 0.0).to(tl.float32)
    z = tl.rsqrt(tl.sum(x * x, axis=0) / D + 1.0e-6)
    tl.store(Y + t * D + j, x * z, j < D)


def slices(sizes, chunk=2048):
    start = 0
    for m, n in enumerate(sizes):
        for i in range(0, n, chunk):
            yield (
                slice(start + i, start + min(i + chunk, n)),
                [min(n - i, chunk) if j == m else 0 for j in range(len(sizes))],
            )
        start += n


def pre(self, s, ctx):
    t, n, d = s.shape
    assert n == 4 and d % 512 == 0 and s.is_contiguous()
    h = torch.empty(((t + 3) // 4 * 4, 24), device=s.device, dtype=torch.float32)
    for sl, sz in slices(ctx.sizes, 4096):
        z = torch.empty((len(s[sl]), n * d), dtype=torch.float32, device=s.device)
        _norm[(len(z),)](s[sl], z, n * d, triton.next_power_of_2(n * d), num_warps=16)
        h[sl] = self.proj(z, sz) + self.bias
        del z
    r = s.new_empty(len(h), 4, 4)
    p = s.new_empty(len(h), 8)
    _sink[(len(h) // 4,)](h, r, p, num_warps=1)
    y = s.new_empty(t, d)
    _mix[(t, d // 512)](s, p, r, y, d, False, 512)
    return p, r, y


def layer(self, x, rope, ctx):
    s = x.view(len(x), 4, -1)
    for hc, fn, args in (
        (self.mhc_attn, self.attention, (rope, ctx)),
        (self.mhc_mlp, self.mlp, (ctx,)),
    ):
        p, r, inp = pre(hc, s, ctx)
        out = fn(inp, *args)
        del inp
        assert out.is_contiguous()
        _mix[(len(s), s.size(2) // 512)](s, p, r, out, s.size(2), True, 512)
        del out, p, r
    return x


def dense(self, x, ctx):
    y = torch.empty_like(x)
    for sl, sz in slices(ctx.sizes):
        z = self.pre_norm(x[sl], sz)
        y[sl] = self.down_proj(sw(self.gate_up_proj(z, sz)), sz)
    return y


def moe(self, x, ctx):
    z = torch.empty_like(x)
    for sl, sz in slices(ctx.sizes):
        z[sl] = self.pre_norm(x[sl], sz)
    routed = self.merge_linear(self.moe_mlp(self.split_linear(z)))
    for sl, sz in slices(ctx.sizes):
        shared = self.shared_down_proj(sw(self.shared_gate_up_proj(z[sl])))
        specific = self.modality_down_proj(sw(self.modality_gate_up_proj(z[sl], sz)), sz)
        routed[sl].add_(shared + specific)
    return routed


@triton.jit
def _scale(Y, L, S, H: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    ptr = Y + (t * H + h) * D + tl.arange(0, D)
    w = tl.sigmoid(tl.load(L + h * STRIDE + t) - tl.load(S + h))
    tl.store(ptr, tl.load(ptr).to(tl.float32) * w)


def attention(self, x, rope, ctx):
    from inference.infra import parallel
    from inference.model import magi2 as m

    rows, H, G, D = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
    x = self.pre_norm(x, ctx.sizes)
    gate = self.linear_g(x.float(), ctx.sizes).sigmoid()
    fused = os.getenv("MAGI_FUSE_QK", "1") == "1"
    if fused:
        from magi2_gb10.runtime.qk96 import pack

        h, g = H // 4, G // 4
        packed = pack(self, self.linear_qkv(x, ctx.sizes), ctx, rope)
        del x
    else:
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], 1)
        q = m.apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = m.apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]
        h, g = H // 4, G // 4
        packed = torch.cat([u.reshape(rows, 4, -1, D) for u in (q, k, v)], 2)
        del q, k, v, x
    all_heads = parallel.seq_to_head(packed.flatten(1, 2))
    del packed
    q, k, v = all_heads[: ctx.valid].split([h, g, g], 1)
    y, lse, _ = m.flash_attn_func(q[None], k[None], v[None], softmax_scale=D**-0.5, return_attn_probs=True)
    del q, k, v, all_heads
    y = y[0].contiguous()
    sinks = self.sinks.chunk(4)[parallel.rank()]
    _scale[(len(y), h)](y, lse, sinks, h, D, lse.stride(1), num_warps=1)
    if len(y) < rows * 4:
        y = torch.nn.functional.pad(y, (0, 0, 0, 0, 0, rows * 4 - len(y)))
    out = parallel.head_to_seq(y)
    del y
    if fused:
        from magi2_gb10.runtime.qk96 import gate as apply_gate

        return self.linear_proj(apply_gate(out, gate, ctx).flatten(1), ctx.sizes)
    z = torch.empty_like(out)
    for i in range(0, rows, 4096):
        sl = slice(i, i + 4096)
        z[sl] = out[ctx.perm[sl]].float() * gate[sl, :, None]
    return self.linear_proj(z.flatten(1), ctx.sizes)
