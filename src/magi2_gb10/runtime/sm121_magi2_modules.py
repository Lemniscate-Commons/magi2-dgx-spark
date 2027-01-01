"""Meta surgery and strict, one-tensor-at-a-time assignment of MAGI EP4 weights."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from magi2_gb10.runtime.attention_backend import install
from magi2_gb10.runtime import p0_kernels as p0
from magi2_gb10.runtime.stream_load import stream

install()
from functools import lru_cache

from magi2_gb10.runtime import flashinfer_magi as fi
from inference.common.magi2_config import load_config
from inference.infra import parallel
from inference.model import magi2 as mag

from magi2_gb10.runtime.precision import sm121_mxfp8_linear
from magi2_gb10.paths import CONFIG, SOURCE

PROJ = (
    "attention.linear_proj",
    "attention.linear_qkv",
    "mlp.merge_linear",
    "mlp.modality_down_proj",
    "mlp.modality_gate_up_proj",
    "mlp.shared_down_proj",
    "mlp.shared_gate_up_proj",
)
POST = mag.HyperConnection.post


def chunk_post(s, out, h_post, h_res, chunk=1024):
    result = torch.empty_like(s)
    for i in range(0, len(s), chunk):
        a = slice(i, i + chunk)
        result[a] = POST(s[a], out[a], h_post[a], h_res[a])
    return result


def chunk_pre(self, s, ctx):
    # Preserve modality and row order even when a chunk straddles a boundary.
    pieces = []
    for i in range(0, len(s), 1024):
        offsets = [0]
        for n in ctx.sizes:
            offsets.append(offsets[-1] + n)
        sizes = [max(0, min(i + 1024, b) - max(i, a)) for a, b in zip(offsets, offsets[1:])]
        from types import SimpleNamespace

        pieces.append(mag.HyperConnection.pre(self, s[i : i + 1024], SimpleNamespace(sizes=sizes)))
    return tuple(torch.cat(v) for v in zip(*pieces))


@lru_cache(maxsize=4)
def byte_table(device):
    code = torch.arange(256, device=device)
    pair = torch.stack((code >> 4, code & 15), 1)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    return mag[pair & 7] * torch.where(pair & 8 != 0, -1.0, 1.0)


@lru_cache(maxsize=4)
def reverse_table(device):
    return byte_table(device).flip(1).contiguous()


def unpack_batch(q, s, g):
    # CK even-high nibble order. Unswizzle each expert independently.
    batch, n, k2 = q.shape
    scales = (
        s.reshape(batch, n // 128, k2 // 32, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(batch, n, k2 // 8)
        .float()
        * g.float()[:, None, None]
    )
    values = byte_table(q.device)[q.int()].view(batch, n, k2 // 8, 16)
    return values.mul_(scales[..., None]).view(batch, n, k2 * 2).bfloat16()


class Packed(nn.Module):
    def __init__(self, shape, expert=False):
        super().__init__()
        *lead, k = shape
        key = "nvfp4" if expert else "mxfp8"
        self.register_buffer(
            key + "_weight",
            torch.empty(
                *lead,
                k // 2 if expert else k,
                dtype=torch.uint8 if expert else torch.float8_e4m3fn,
                device="meta",
            ),
        )
        self.register_buffer(
            key + "_scales",
            torch.empty(
                *lead,
                k // (16 if expert else 32),
                dtype=torch.float8_e4m3fn if expert else torch.uint8,
                device="meta",
            ),
        )
        if expert:
            self.register_buffer(
                "nvfp4_global_scale",
                torch.empty(lead[0], dtype=torch.float32, device="meta"),
            )

    def apply_many(self, xs, indices, swap):
        q, s, g = self.nvfp4_weight, self.nvfp4_scales, self.nvfp4_global_scale
        if indices[-1] - indices[0] + 1 == len(indices):
            sl = slice(indices[0], indices[-1] + 1)
            q, s, g = q[sl], s[sl], g[sl]
        else:
            sel = torch.tensor(indices, device=q.device)
            q, s, g = (
                q.index_select(0, sel),
                s.view(torch.uint8).index_select(0, sel).view(s.dtype),
                g[sel],
            )
        if swap is None:
            if q.is_cuda and q.shape[1:] in ((4096, 256), (512, 1024)):
                from magi2_gb10.runtime.unpack_sm121 import unpack

                weights = unpack(q, s, g, byte_table(q.device))
            else:
                weights = unpack_batch(q, s, g)
            return [F.linear(x, w) for x, w in zip(xs, weights)]
        return fi.grouped(xs, q, s, g, swap)


class MX(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.weight = Packed(linear.weight.shape)
        self.groups = linear.num_modality

    def forward(self, x, sizes=None):
        q, s = self.weight.mxfp8_weight, self.weight.mxfp8_scales
        if self.groups == 1:
            return sm121_mxfp8_linear(x, q, s)
        if getattr(self, "single_out", False):
            if sum(sizes) != x.shape[0] or len(sizes) != self.groups:
                raise ValueError("MX group mismatch")
            sizes_active = [(j, n) for j, n in enumerate(sizes) if n]
            weights = q.chunk(self.groups)
            scales = s.chunk(self.groups)
            if len(sizes_active) == 1:
                j = sizes_active[0][0]
                return sm121_mxfp8_linear(x, weights[j], scales[j])
            # The public GEMM API owns its output. With mixed groups, bound
            # the live temporaries to one run; there is no cat of full slabs.
            dest = x.new_empty((len(x), weights[0].size(0)), dtype=torch.bfloat16)
            begin = 0
            for j, n in sizes_active:
                sub = slice(begin, begin + n)
                dest[sub].copy_(sm121_mxfp8_linear(x[sub], weights[j], scales[j]))
                begin += n
            return dest
        return torch.cat(
            [
                sm121_mxfp8_linear(rows, b, c)
                for rows, b, c in zip(x.split(sizes), q.chunk(self.groups), s.chunk(self.groups))
                if len(rows)
            ]
        )


def routing(m, x, max_routes=131072):
    # Sort indices only. Gather the inputs of at most max_routes routes per launch.
    S, H, D = x.shape
    result = torch.zeros(S, H, D, dtype=torch.float32, device=x.device)
    for begin in range(0, S, max_routes):
        block = x[begin : begin + max_routes]
        probs, ids = m._route(block)
        for h in range(H):
            flat = ids[h].flatten()
            order = flat.argsort(stable=True)
            counts = torch.bincount(flat, minlength=m.num_experts).tolist()
            cursor = 0
            batch = []
            nr = 0

            def flush():
                nonlocal nr
                if not batch:
                    return
                tokens = torch.cat([b[1] for b in batch])
                indices = [b[0] for b in batch]
                rows = block[:, h].index_select(0, tokens // m.top_k).split([len(b[1]) for b in batch])
                outs = m.evaluate(rows, indices)
                weights = probs[h].flatten()[tokens, None]
                result[begin : begin + len(block), h].index_add_(
                    0, tokens // m.top_k, torch.cat(outs).float() * weights
                )
                batch.clear()
                nr = 0

            for e, count in enumerate(counts):
                if not count:
                    continue
                if nr + count > max_routes or len(batch) >= 32:
                    flush()
                batch.append((h * m.num_experts + e, order[cursor : cursor + count]))
                nr += count
                cursor += count
            flush()
    return result.to(x.dtype)


class EP(mag.MultiHeadMoE):
    def _route(self, x):
        if self.router.weight.size(0) == self.local_heads * self.num_experts:
            from magi2_gb10.runtime import p0_route_fused

            return p0_route_fused.bmm_route(self, x)
        return super()._route(x)

    def evaluate(self, xs, ids):
        gu = self.W_gate_up.apply_many(xs, ids, self.swap)
        hid = [mag.swiglu7(y).to(y.dtype) for y in gu]
        del gu
        return self.W_down.apply_many(hid, ids, self.swap)

    def forward(self, x):
        heads = parallel.seq_to_head(x.view(len(x), self.num_heads, self.d_head))
        from magi2_gb10.runtime import p0_route

        if self.backend == "w4a16" and getattr(self, "fused", False):
            total_steps = getattr(self, "total_steps", 16)
            if (
                getattr(self, "moe_precision", "w4a16") == "int8"
                and total_steps > 3
                and 2 <= self.step <= total_steps - 2
            ):
                from magi2_gb10.runtime import int8_moe

                if not (
                    getattr(self, "router_kind", "base") == "ieee"
                    and getattr(self, "router_tile", 8) == 8
                    and self.indirect
                    and heads.is_contiguous()
                ):
                    raise RuntimeError("Protected INT8 MoE requires IEEE tile-8 indirect contiguous EP4 routing")
                out = int8_moe.fused(
                    self,
                    heads,
                    byte_table(heads.device),
                    int8_moe.DEFAULT_RECIPE,
                    native=True,
                    pr=getattr(self, "breakdown", None),
                    asm=getattr(self, "int8_asm", None),
                    config=int8_moe.DEFAULT_CONFIG,
                )
                return parallel.head_to_seq(out).reshape(len(x), -1)
            from magi2_gb10.runtime import p0_route_fused

            legacy = getattr(self, "legacy", True)
            out = p0_route_fused.routing(
                self,
                heads,
                byte_table(heads.device),
                self.indirect,
                getattr(self, "breakdown", None),
                reuse_heads=True,
                block_s=(100000 if len(heads) > 131072 else len(heads)) if legacy else None,
                schedule="k32" if legacy else "k32wide",
            )
            return parallel.head_to_seq(out).reshape(len(x), -1)

        if getattr(self, "capture", False):
            self.sample = heads.detach()
            self.capture = False
        lut = byte_table(heads.device)
        if self.swap:
            lut = reverse_table(heads.device)
        if self.backend == "w4a16" or (self.backend == "flashinfer_hybrid" and self.step < 2):
            out = p0_route.routing(self, heads, lut)
        else:
            from magi2_gb10.runtime import fi_batched

            if self.backend == "flashinfer_w4a4":
                out = fi_batched.routing(self, heads)
            else:
                video, other = self.indices
                out = torch.empty_like(heads)
                if len(video):
                    out.index_copy_(0, video, fi_batched.routing(self, heads.index_select(0, video)))
                if len(other):
                    out.index_copy_(
                        0,
                        other,
                        p0_route.routing(self, heads.index_select(0, other), lut),
                    )
        return parallel.head_to_seq(out).reshape(len(x), -1)


class KVAttention(mag.Attention):
    def forward(self, x, rope, ctx):
        rows, H, G, D = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        gate = self.linear_g(x.float(), ctx.sizes).sigmoid()
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], 1)
        q = mag.apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = mag.apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        kv = parallel.gather_rows(torch.stack([k, v.reshape(rows, G, D)[ctx.inv_perm]], 1))[: ctx.valid]
        valid = max(0, min(rows, ctx.valid - parallel.rank() * rows))
        y = torch.zeros_like(q)
        if valid:
            o, lse, _ = mag.flash_attn_func(
                q[None, :valid],
                kv[None, :, 0],
                kv[None, :, 1],
                softmax_scale=D**-0.5,
                return_attn_probs=True,
            )
            y[:valid] = (o[0].float() * torch.sigmoid(lse[0].T - self.sinks)[..., None]).bfloat16()
        return self.linear_proj((y[ctx.perm].float() * gate[..., None]).flatten(1).bfloat16(), ctx.sizes)


DENSE = (
    "attention.linear_qkv",
    "attention.linear_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
)


def build(
    rank,
    split="bf16",
    backend="w4a16",
    kv=False,
    config=CONFIG,
    dense_mxfp8=False,
    local_router=False,
    fused=False,
    indirect=False,
):
    if split not in ("bf16", "mxfp8") or backend not in (
        "w4a16",
        "flashinfer_w4a4",
        "flashinfer_hybrid",
    ):
        raise ValueError("bad format")
    with (
        patch.object(parallel, "world_size", return_value=4),
        patch.object(parallel, "rank", return_value=rank),
        torch.device("meta"),
    ):
        model = mag.Magi2Transformer(load_config(str(config)).arch_config)
    index = SOURCE / "base" if Path(config) == CONFIG else Path(config).parent
    idx = json.loads((index / "model.safetensors.index.json").read_text())["weight_map"]
    if len(idx) != 856 or set(idx) != set(model.state_dict()):
        raise ValueError(set(idx) ^ set(model.state_dict()))

    for i, l in enumerate(model.block.layers):
        l.attention.layer_index = i
        l.forward = p0.layer.__get__(l)
        l.mlp.forward = (p0.moe if hasattr(l.mlp, "moe_mlp") else p0.dense).__get__(l.mlp)
        if not kv:
            l.attention.forward = p0.attention.__get__(l.attention)
        if kv:
            l.attention.__class__ = KVAttention
        if not 2 <= i <= 37:
            if dense_mxfp8:
                for path in DENSE:
                    l.set_submodule(path, MX(l.get_submodule(path)))
            continue
        for path in PROJ + (("mlp.split_linear",) if split == "mxfp8" else ()):
            l.set_submodule(path, MX(l.get_submodule(path)))
        m = l.mlp.moe_mlp
        m.__class__ = EP
        m.swap = None
        m.backend = backend
        m.step = 0
        m.fused = fused
        m.indirect = indirect
        if local_router:
            if not (m.local_heads == 4 and m.head_start == rank * 4):
                raise ValueError('sm121_magi2_modules: m.local_heads == 4 and m.head_start == rank * 4')
            count = m.local_heads * m.num_experts
            m.router.weight = nn.Parameter(m.router.weight[:count], requires_grad=False)
            m.router.expert_bias = m.router.expert_bias[:count]

        for k in ["W_gate_up", "W_down"]:
            shape = getattr(m, k).shape
            delattr(m, k)
            setattr(m, k, Packed(shape, True))
    return model.eval().requires_grad_(False)


def load(
    root,
    rank,
    split,
    backend,
    kv,
    device,
    dense_mxfp8=False,
    local_router=False,
    fused=False,
    indirect=False,
    shard_dense=False,
    inventory=None,
    manifest_sha256=None,
):
    model = build(
        rank,
        split,
        backend,
        kv,
        root / "base/config.json",
        dense_mxfp8,
        local_router,
        fused,
        indirect,
    )
    if backend.startswith("flashinfer_"):
        swap = fi.probe(device)
        for m in model.modules():
            if isinstance(m, EP):
                m.swap = swap
    targets = model.state_dict()
    book = None
    if shard_dense:
        from magi2_gb10.runtime.flat_shards import FlatShards

        if not (local_router and not dense_mxfp8 and split == "bf16" and backend == "w4a16" and fused):
            raise ValueError("Sharding requires the original BF16 boundaries/split, W4A16 and local router")
        book = FlatShards(targets, rank, device, manifest_sha256)
    files = [root / f"base/model-{i:05d}-of-00041.safetensors" for i in [1, 2, 3, 40, 41]]
    for i in range(2, 38):
        p = root / f"quant_46/layer_{i:02d}"
        files.extend(
            [
                p / "shared_dense_mxfp8.safetensors",
                p / f"rank{rank}_moe_nvfp4.safetensors",
            ]
        )
        if split == "bf16":
            files.append(p / "split_linear_bf16.safetensors")
    if dense_mxfp8:
        files.append(root / "quant_46/dense_0_1_38_39_mxfp8.safetensors")
    stream(
        model,
        files,
        targets,
        device,
        split == "bf16",
        rank=rank if local_router else None,
        dense=dense_mxfp8,
        book=book,
        inventory=inventory,
    )
    if book is not None:
        book.bind(model)
    if backend.startswith("flashinfer_") and swap:
        for m in model.modules():
            if isinstance(m, EP):
                for part in (m.W_down, m.W_gate_up):
                    for slab in part.nvfp4_weight.split(32):
                        slab.copy_(fi.swap_nibbles(slab))
    model.pre_adapter.rope = mag.FourierRope(96, True).to(device)
    if any(t.is_meta for t in [*model.parameters(), *model.buffers()]):
        raise ValueError("meta remains")
    return model
