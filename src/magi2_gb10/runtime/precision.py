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
