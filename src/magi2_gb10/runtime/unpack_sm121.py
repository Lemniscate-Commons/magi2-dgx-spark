"""SM121 W4A16 unpack. NVFP4 byte high nibble first. One BF16 output buffer."""

import triton
import triton.language as tl
import torch


@triton.jit
def _unpack(Q, S, G, LUT, Y, N: tl.constexpr, K2: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * B + tl.arange(0, B)
    code = tl.load(Q + off).to(tl.int32)
    # Inverse 128-row x 4-column scale swizzle.
    row = off // K2
    col = (off % K2) // 8
    idx = (((row // 128) * (K2 // 32) + col // 4) * 32 + row % 32) * 16 + (row % 128) // 32 * 4 + col % 4
    scale = tl.load(S + idx).to(tl.float32) * tl.load(G + row // N).to(tl.float32)
    even = tl.load(LUT + 2 * code) * scale
    odd = tl.load(LUT + 2 * code + 1) * scale
    y = tl.interleave(even, odd)
    tl.store(Y + pid * (2 * B) + tl.arange(0, 2 * B), y.to(tl.bfloat16))


def unpack(q, s, g, lut, out=None):
    batch, n, k2 = q.shape
    if not (all(t.is_contiguous() for t in (q, s, g, lut)) and n % 128 == 0 and k2 % 32 == 0):
        raise ValueError('unpack_sm121: all(t.is_contiguous() for t in (q, s, g, lut)) and n % 128 == 0 and k2 % 32 == 0')
    if out is None:
        out = torch.empty(batch, n, k2 * 2, device=q.device, dtype=torch.bfloat16)
    _unpack[(q.numel() // 512,)](q, s, g, lut, out, n, k2, 512)
    return out
