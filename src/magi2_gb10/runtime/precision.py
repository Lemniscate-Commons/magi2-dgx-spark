"""Hardware MXFP8 projection shared by the runtime and parity checks."""

import torch


def sm121_mxfp8_linear(x: torch.Tensor, w_q: torch.Tensor, w_s_u8: torch.Tensor) -> torch.Tensor:
    """Live Blackwell SM121 MXFP8 GEMM consuming our CPU-packed weight & uint8 swizzled E8M0 scales."""
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    m = x2d.shape[0]
    import comfy_kitchen as ck

    qx, sx = ck.quantize_mxfp8(x2d, pad_32x=True)
    ws = w_s_u8.view(torch.float8_e8m0fnu)
    out = ck.scaled_mm_mxfp8(qx, w_q, sx, ws, out_dtype=torch.bfloat16)
    return out[:m, : w_q.shape[0]].reshape(*orig_shape, w_q.shape[0])


def inspect_variant(ref, lse, candidate, restored):
    """Compare GQA output and natural-log LSE without storing extra full-precision copies."""
    import math
    from magi2_gb10.runtime.layer_utils import cos

    if (
        ref.shape != candidate.shape
        or lse.shape != restored.shape
        or lse.ndim != 3
        or lse.shape[0] != 1
        or not lse.numel()
    ):
        raise ValueError("Incompatible attention samples")
    error = (lse - restored).abs().squeeze(0)
    if (
        not torch.isfinite(error).all()
        or not torch.isfinite(candidate).all()
        or not torch.isfinite(ref).all()
    ):
        raise FloatingPointError("Nonfinite attention sample")
    signal = noise = 0.0
    for x, y in zip(ref.split(4096), candidate.split(4096)):
        signal += float(x.float().square().sum())
        noise += float((x.float() - y.float()).square().sum())
    maximum, rows = error.max(1)
    return dict(
        max_abs=float(maximum.max()),
        max_per_head=maximum.tolist(),
        worst_idx=rows.tolist(),
        mean=float(error.mean()),
        bad_rows=int((error > 0.08).any(0).sum()),
        cos=cos(ref, candidate),
        snr_db=10 * math.log10(max(signal, 1e-30) / max(noise, 1e-30)),
    )
