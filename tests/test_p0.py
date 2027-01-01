"""Fixed seed, real packed layer-02, baseline W4A16 vs optimized, including uneven routes."""

import json, time, sys
from magi2_gb10.paths import MODEL
from pathlib import Path
import torch as t
from magi2_gb10.runtime import sm121_magi2_modules as sm
from magi2_gb10.runtime import p0_route as rt
from magi2_gb10.runtime import p0_kernels as kp
from types import SimpleNamespace


@t.no_grad()
def test(rank):
    dev = t.device("cuda:0")
    t.manual_seed(121)
    t.backends.cuda.matmul.allow_tf32 = False

    def cos(a, b):
        return t.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()

    def timed(fn):
        t.cuda.synchronize()
        start = time.perf_counter()
        y = fn()
        t.cuda.synchronize()
        return y, round((time.perf_counter() - start) * 1000, 3)

    q = t.randn(1, 1025, 20, 128, dtype=t.bfloat16, device=dev)
    q, k, v = q.split([16, 2, 2], 2)
    y, l, _ = sm.mag.flash_attn_func(q, k, v, return_attn_probs=True)
    y0, l0, _ = sm.mag.flash_attn_func(
        q.contiguous(),
        k.repeat_interleave(8, 2),
        v.repeat_interleave(8, 2),
        return_attn_probs=True,
    )
    print("GQA", y.shape, l.shape, cos(y, y0), (l - l0).abs().max().item())
    if not (cos(y, y0) > 0.99999 and t.allclose(l, l0, atol=1.0e-4)):
        raise AssertionError('test_p0: cos(y, y0) > 0.99999 and t.allclose(l, l0, atol=1.0e-4)')
    root = MODEL / f"ep4_ready/rank{rank}"
    net = sm.build(rank, config=root / "base/config.json")
    folder = root / "quant_46/layer_02"
    targets = {k: v for k, v in net.state_dict().items() if k.startswith("block.layers.2.")}
    sm.stream(
        net,
        [
            folder / f
            for f in (
                "shared_dense_mxfp8.safetensors",
                f"rank{rank}_moe_nvfp4.safetensors",
                "split_linear_bf16.safetensors",
            )
        ],
        targets,
        dev,
        True,
    )
    layer = net.block.layers[2]
    hc = layer.mhc_attn
    s = t.randn(513, 4, 6144, device=dev, dtype=t.bfloat16)
    ctx = SimpleNamespace(sizes=[480, 11, 22])
    post, res, orig = hc.pre(s, ctx)
    p, r, new = kp.pre(hc, s, ctx)
    ref = hc.post(s, orig, post, res)
    kp._mix[(len(s), 12)](s, p, r, new, 6144, True, 512)
    print("mHC pre/post", cos(orig, new), cos(s, ref))
    if not (min(cos(orig, new), cos(s, ref)) > 0.9999):
        raise AssertionError('test_p0: min(cos(orig, new), cos(s, ref)) > 0.9999')
    gu = t.randn(257, 4096, device=dev, dtype=t.bfloat16) * 9
    if not (cos(kp.sw(gu), sm.mag.swiglu7(gu).bfloat16()) > 0.99999):
        raise AssertionError('test_p0: cos(kp.sw(gu), sm.mag.swiglu7(gu).bfloat16()) > 0.99999')
    m = layer.mlp.moe_mlp
    x = t.randn(4097, 4, 512, device=dev, dtype=t.bfloat16)
    suffix = ""
    if len(sys.argv) > 2:
        x = t.load(sys.argv[2], map_location=dev, weights_only=True)
        suffix = "-real"
    ref_ids = m._route(x)[1]
    orig = m._route
    route = []

    def capture(a):
        out = orig(a)
        route.append(out[1])
        return out

    m._route = capture
    ref, baseline = timed(lambda: sm.routing(m, x))
    print("reference", baseline)
    report = dict(rank=rank, baseline_ms=baseline, tokens=len(x), results={})
    for kind in ("triton", "torch"):
        fn = lambda: rt.routing(m, x, sm.byte_table(dev), kind)
        fn()
        y, ms = timed(fn)
        exact = all(t.equal(ids, ref_ids) for ids in route)
        c = cos(ref, y)
        report["results"][kind] = dict(ms=ms, cos=c, route_match=exact)
        print(kind, report["results"][kind])
        Path(f"parity{rank}{suffix}.json").write_text(json.dumps(report, indent=2))
        if not (c > 0.9999 and exact):
            raise AssertionError('test_p0: c > 0.9999 and exact')
    if suffix:
        import statistics

        m._route = orig
        history = {"torch": [], "triton": []}
        for idx in range(8):
            for kind in list(history)[:: (-1 if idx % 2 else 1)]:
                _, ms = timed(lambda: rt.routing(m, x, sm.byte_table(dev), kind))
                history[kind].append(ms)
        print(history)
        print("medians", {k: statistics.median(v) for k, v in history.items()})
    print("PASS")


if __name__ == "__main__":
    test(int(sys.argv[1]))
