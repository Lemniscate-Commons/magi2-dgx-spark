"""Compare batched quantization to the independent per-expert reference on GPU."""

import torch as t
from types import SimpleNamespace
from magi2_gb10.runtime import fi_batched as fast
from magi2_gb10.runtime import flashinfer_magi as ref
from flashinfer import SfLayout, nvfp4_quantize


def main():
    t.manual_seed(121)
    d = "cuda"
    swap = ref.probe(d)
    print("onehot swap", swap, flush=True)
    for k, n in [(512, 128), (2048, 128)]:
        sizes = [1, 4, 7, 129, 1003]
        x = t.randn(sum(sizes), k, dtype=t.bfloat16, device=d)
        ids = t.repeat_interleave(t.arange(len(sizes), device=d), t.tensor(sizes, device=d))
        dest, ptr = fast.mapping(ids, len(sizes))
        q, s, g = fast.quant(x, ids, dest, ptr)
        for i, rows in enumerate(x.split(sizes)):
            data, _ = ref.pad4(rows)
            z, ss = nvfp4_quantize(data, g[i].reciprocal(), sfLayout=SfLayout.layout_128x4, do_shuffle=False)
            pos = int(ptr[i])
            off = (pos + i * 127) // 128 * 128
            print(
                k,
                len(rows),
                "q",
                (q[pos : pos + len(rows)] == z[: len(rows)]).float().mean().item(),
                "scales",
                (s[off : off + len(ss)] == ss.view(t.uint8)).float().mean().item(),
                flush=True,
            )
        w = t.randint(0, 255, (len(sizes), n, k // 2), device=d, dtype=t.uint8)
        scale = t.rand((len(sizes), n, k // 16), device=d).to(t.float8_e4m3fn)
        gain = t.rand(len(sizes), device=d)
        y0 = t.cat(ref.grouped(list(x.split(sizes)), w, scale, gain, swap))
        module = SimpleNamespace(
            nvfp4_weight=ref.swap_nibbles(w) if swap else w,
            nvfp4_scales=scale,
            nvfp4_global_scale=gain,
        )
        y = fast.grouped(x, ids, dest, ptr, module, 0)[dest.long()]
        c = t.nn.functional.cosine_similarity(y0.float().flatten(), y.float().flatten(), dim=0)
        print("vs reference", c.item(), flush=True)
        if not (c > 0.999):
            raise AssertionError('test_fi: c > 0.999')
    print("PASS")


if __name__ == "__main__":
    main()
