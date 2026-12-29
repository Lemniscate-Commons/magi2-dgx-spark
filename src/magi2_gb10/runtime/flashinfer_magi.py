"""FlashInfer SM12x grouped GEMM adapter. Probe B against independently packed A."""

import torch
from torch.nn import functional as F


def swap_nibbles(q):
    return (q << 4) | (q >> 4)


def pad4(x):
    return F.pad(x, (0, 0, 0, -len(x) % 4)), len(x)


def grouped(xs, q, s, g, swap):
    # Small independent ABI reference only. Serving uses fi_batched.
    from flashinfer import SfLayout, nvfp4_quantize
    from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise

    packed, scales, alpha, sizes, offsets = [], [], [], [], [0]
    for i, x in enumerate(xs):
        a, n = pad4(x)
        if not n:
            raise ValueError("filter empty experts before packing")
        ga = (a.abs().amax().float() / 2688).clamp_min(1e-12)
        qa, sa = nvfp4_quantize(a, ga.reciprocal(), sfLayout=SfLayout.layout_128x4, do_shuffle=False)
        start = (offsets[-1] + 127 * i) // 128 * 128
        packed.append(qa)
        scales.append((start, sa))
        sizes.append(n)
        alpha.append(ga * g[i].float())
        offsets.append(offsets[-1] + len(a))
    sf = sa.new_zeros(start + sa.size(0), sa.size(1))
    for start, block in scales:
        sf[start : start + len(block)] = block
    ind = torch.tensor(offsets, dtype=torch.int32, device=q.device)
    y = group_gemm_nvfp4_nt_groupwise(
        torch.cat(packed),
        swap_nibbles(q) if swap else q,
        sf,
        s.view(torch.uint8),
        ind,
        torch.stack(alpha).float(),
        tile_m=128,
        tile_n=128,
        tile_k=128,
        swap_ab=True,
        out_dtype=torch.bfloat16,
    )
    return [y[o : o + n] for o, n in zip(offsets, sizes)]


def probe(device):
    # B is manually CK encoded: first two coefficients +1 and -2; block scale 1.
    q = torch.zeros(2, 128, 64, dtype=torch.uint8, device=device)
    q[:, :, 0] = 0x2C
    s = torch.ones(2, 128, 8, device=device).to(torch.float8_e4m3fn)
    g = torch.tensor([2.0, 0.5], device=device)
    x = torch.eye(128, device=device, dtype=torch.bfloat16)[:2]
    rows = [x[:1], x.repeat(4, 1)[:7]]
    expected = [(z[:, :1].float() - 2 * z[:, 1:2].float()) * g[i] for i, z in enumerate(rows)]
    passing = []
    for swap in [False, True]:
        outputs = grouped(rows, q, s, g, swap)
        if all(
            y.shape == (len(e), 128) and torch.allclose(y.float(), e.expand_as(y), atol=0.01, rtol=0.01)
            for y, e in zip(outputs, expected)
        ):
            passing.append(swap)
    if len(passing) != 1:
        raise RuntimeError(f"ambiguous FlashInfer nibble probe {passing}")
    return passing[0]
