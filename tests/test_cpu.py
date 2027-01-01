import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from magi2_gb10.runtime import flashinfer_magi as fi
from magi2_gb10.runtime import sm121_magi2_modules as sm
import torch
from inference.model import magi2 as m
from magi2_gb10.runtime.qwen_pack import spec
from magi2_gb10.runtime.stage_a_encode_tp4 import build

from magi2_gb10.quant import verify_layer02 as v


def test_probe_contract():
    """Emulate the documented even-low ABI on CPU. This does not run FlashInfer."""
    from types import SimpleNamespace

    def quant(a, factor, **kw):
        if not (len(a) % 4 == 0 and factor.item() == 2688):
            raise AssertionError('test_cpu: len(a) % 4 == 0 and factor.item() == 2688')
        return a, torch.full((128, 8), 448.0, dtype=torch.float32)

    def gemm(a, b, sa, sb, offset, alpha, **kw):
        if not (offset.dtype == torch.int32 and offset.tolist() == [0, 4, 12]):
            raise AssertionError('test_cpu: offset.dtype == torch.int32 and offset.tolist() == [0, 4, 12]')
        if not (sa.shape == (256, 8) and sb.dtype == torch.uint8):
            raise AssertionError('test_cpu: sa.shape == (256, 8) and sb.dtype == torch.uint8')
        torch.testing.assert_close(alpha, torch.tensor([2.0, 0.5]) / 2688)
        outputs = []
        for i, x in enumerate(a.split([4, 8])):
            w = sm.unpack_batch(
                fi.swap_nibbles(b[i : i + 1]), sb[i : i + 1].view(torch.float8_e4m3fn), alpha[i : i + 1]
            )
            outputs.append((x.float() * 2688) @ w[0].float().T)
        return torch.cat(outputs).bfloat16()

    mods = {
        "flashinfer": SimpleNamespace(SfLayout=SimpleNamespace(layout_128x4=1), nvfp4_quantize=quant),
        "flashinfer.gemm": SimpleNamespace(group_gemm_nvfp4_nt_groupwise=gemm),
    }
    with patch.dict(sys.modules, mods):
        if not (fi.probe("cpu") is True):
            raise AssertionError('test_cpu: fi.probe("cpu") is True')
    print("PASS simulated even-low ABI, asymmetric probe, alpha, offsets and padding")


def test_meta():
    cfg, index, h, head, n = spec()
    for rank in range(4):
        a = build(cfg, rank)
        if not (all(t.is_meta for t in a.parameters())):
            raise AssertionError('test_cpu: all(t.is_meta for t in a.parameters())')
        if not (sum(t.nbytes for t in a.parameters()) == 13050605624 and n == 13050619064):
            raise AssertionError('test_cpu: sum(t.nbytes for t in a.parameters()) == 13050605624 and n == 13050619064')
        if not ({k: list(t.shape) for k, t in a.state_dict().items()} == {k: d["shape"] for k, d in h.items()}):
            raise AssertionError('test_cpu: {k: list(t.shape) for k, t in a.state_dict().items()} == {k: d["shape"] for k, d in h.items()}')
        print(rank, "Qwen", len(h), n, "file", len(head) + n)
        for fmt, expected in [("bf16", 91632567808), ("mxfp8", 89877251584)]:
            b = sm.build(rank, fmt, kv=rank % 2)
            weights = b.state_dict()
            total = sum(t.nbytes for t in weights.values())
            print(rank, "DiT", fmt, "856 source keys", len(weights), "packed tensors", total, flush=True)
            if not (total == expected and all(t.is_meta for t in weights.values())):
                raise AssertionError('test_cpu: total == expected and all(t.is_meta for t in weights.values())')
            if not (isinstance(b.block.layers[2].mlp.split_linear, sm.MX) == (fmt == "mxfp8")):
                raise AssertionError('test_cpu: isinstance(b.block.layers[2].mlp.split_linear, sm.MX) == (fmt == "mxfp8")')
            if not (b.block.layers[2].mlp.moe_mlp.head_start == 4 * rank):
                raise AssertionError('test_cpu: b.block.layers[2].mlp.moe_mlp.head_start == 4 * rank')


@torch.no_grad()
def test_math():
    torch.manual_seed(317)
    x = torch.tensor([-14.0, -2.0, 0.0, 3.0, 10.0])
    y = torch.flip(x, [0])
    if not (torch.equal(v.swiglu7_pair(x, y), m.swiglu7(torch.cat([x, y])))):
        raise AssertionError('test_cpu: torch.equal(v.swiglu7_pair(x, y), m.swiglu7(torch.cat([x, y])))')
    if not (v.swiglu7_pair(x, y)[0] != v.swiglu7_pair(x.clamp(min=-7), y)[0]):
        raise AssertionError('test_cpu: v.swiglu7_pair(x, y)[0] != v.swiglu7_pair(x.clamp(min=-7), y)[0]')
    for empty in [True, False]:
        rope, p, inv, s = v.geometry("cpu", empty)
        if not (torch.isfinite(rope).all() and rope.shape == (512, 96) and sum(s) == 512):
            raise AssertionError('test_cpu: torch.isfinite(rope).all() and rope.shape == (512, 96) and sum(s) == 512')
        if not (sum(s[1::3]) == (0 if empty else 64)):
            raise AssertionError('test_cpu: sum(s[1::3]) == (0 if empty else 64)')
        if not (torch.equal(p[inv], torch.arange(512)) and not torch.equal(p, inv)):
            raise AssertionError('test_cpu: torch.equal(p[inv], torch.arange(512)) and not torch.equal(p, inv)')
        q = torch.randn(512, 2, 128)
        out = v.apply_rope(q, rope)
        if not (torch.equal(out[..., 96:], q[..., 96:].bfloat16())):
            raise AssertionError('test_cpu: torch.equal(out[..., 96:], q[..., 96:].bfloat16())')
    a, b, c, d = torch.randn(47, 4, 13), torch.randn(47, 13), torch.randn(47, 4), torch.randn(47, 4, 4)
    torch.testing.assert_close(sm.chunk_post(a, b, c, d, 7), sm.POST(a, b, c, d))
    hc = m.HyperConnection(4, 8, 3)
    for w in hc.parameters():
        torch.nn.init.normal_(w, std=0.01)
    data = torch.randn(2051, 4, 8)
    ctx = m.ForwardContext(torch.tensor([0] * 1023 + [2] * 1028), 2051)
    torch.testing.assert_close(sm.chunk_pre(hc, data, ctx), hc.pre(data, ctx))
    from types import SimpleNamespace

    cfg = SimpleNamespace(num_heads=4, num_experts=8, top_k=3, route_scale=5.16, expert_intermediate_size=12)
    moe = m.MultiHeadMoE(32, cfg).float()
    for w in moe.parameters():
        torch.nn.init.normal_(w, std=0.1)

    def evaluate(xs, ids):
        return [m.swiglu7(x @ moe.W_gate_up[i].T) @ moe.W_down[i].T for x, i in zip(xs, ids)]

    moe.evaluate = evaluate
    heads = torch.randn(53, 4, 8)
    torch.testing.assert_close(
        sm.routing(moe, heads, 11), moe._experts(heads, *moe._route(heads)), rtol=1e-5, atol=1e-5
    )
    for n in [1, 4, 7, 129]:
        z = torch.randn(n, 3)
        zz, valid = fi.pad4(z)
        if not (not len(zz) % 4 and torch.equal(zz[:valid], z) and not zz[valid:].any()):
            raise AssertionError('test_cpu: not len(zz) % 4 and torch.equal(zz[:valid], z) and not zz[valid:].any()')
    codes = torch.arange(256, dtype=torch.uint8)
    q = torch.randint(0, 256, (4, 256, 128), dtype=torch.uint8)
    scales = torch.rand(4, 256, 16).to(torch.float8_e4m3fn)
    global_scales = torch.rand(4)
    deq = sm.unpack_batch(q, scales, global_scales)
    expected = torch.stack([v.dequant_nvfp4_one(*group) for group in zip(q, scales, global_scales)])
    torch.testing.assert_close(deq, expected, rtol=0, atol=0)
    packed = sm.Packed((4, 256, 256), True)
    packed.nvfp4_weight, packed.nvfp4_scales, packed.nvfp4_global_scale = q, scales, global_scales
    for indices in ([0, 1, 2], [1, 3]):
        xs = [torch.randn(i + 1, 256).bfloat16() for i in indices]
        actual = packed.apply_many(xs, indices, None)
        torch.testing.assert_close(actual, [x @ expected[i].T for x, i in zip(xs, indices)], atol=0, rtol=0)
    if not (torch.equal(fi.swap_nibbles(fi.swap_nibbles(codes)), codes)):
        raise AssertionError('test_cpu: torch.equal(fi.swap_nibbles(fi.swap_nibbles(codes)), codes)')
    if not (v.byte_errors(codes, codes ^ 1) == 256):
        raise AssertionError('test_cpu: v.byte_errors(codes, codes ^ 1) == 256')
    with tempfile.NamedTemporaryFile() as f:
        import struct

        key = "W_down"
        size = 4096 * 512 * 2048 * 2
        h = json.dumps({key: dict(dtype="BF16", shape=[4096, 512, 2048], data_offsets=[0, size])}).encode()
        f.write(struct.pack("<Q", len(h)) + h)
        f.flush()
        with patch("os.fstat", return_value=SimpleNamespace(st_size=size + 8 + len(h))):
            try:
                v.pread_bf16_slice(Path(f.name), key, 0, 1)
            except EOFError:
                pass
            else:
                raise AssertionError("missing EOF")
    print("PASS activation, mixed/empty RoPE, mHC pre/post, route chunks, pad4, swap, ABI, EOF")
    print("flash schema", torch.ops.aten._scaled_dot_product_flash_attention.default._schema)


if __name__ == "__main__":
    if not (os.environ["CUDA_VISIBLE_DEVICES"] == ""):
        raise AssertionError('test_cpu: os.environ["CUDA_VISIBLE_DEVICES"] == ""')
    test_meta()
    test_math()
    test_probe_contract()
    if not (not torch.cuda.is_initialized()):
        raise AssertionError('test_cpu: not torch.cuda.is_initialized()')
