"""Block-scaled temporal snapshots. Nonvisual rows keep BF16 throughout."""

import torch
import math


class Snapshot:
    tile = 128
    chunk = 512

    def __init__(self, x, nv):
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.size(1) % self.tile
            or not 0 <= nv <= len(x)
        ):
            raise ValueError("Unsupported cache tensor")
        self.shape = x.shape
        self.nv = nv
        self.tail = x[nv:].clone()
        self.quant = torch.empty(
            (nv, x.size(1)), dtype=torch.float8_e4m3fn, device=x.device
        )
        self.scale = torch.empty(
            (nv, x.size(1) // self.tile, 1), dtype=torch.float32, device=x.device
        )
        for i in range(0, nv, self.chunk):
            sl = slice(i, min(i + self.chunk, nv))
            z = x[sl].float().view(-1, self.scale.shape[1], self.tile)
            step = z.abs().amax(dim=-1, keepdim=True).clamp_min_(1.0e-14).div_(448.0)
            self.scale[sl].copy_(step)
            self.quant[sl].copy_(z.div_(step).clamp_(-448.0, 448.0).flatten(1))
            del z

    @property
    def nbytes(self):
        return self.quant.nbytes + self.scale.nbytes + self.tail.nbytes

    def read(self, a, b):
        if not 0 <= a <= b <= self.shape[0]:
            raise ValueError("Bad bounds")
        if a >= self.nv:
            return self.tail[a - self.nv : b - self.nv].float()
        assert b <= self.nv
        return (
            self.quant[a:b]
            .float()
            .view(b - a, -1, self.tile)
            .mul_(self.scale[a:b])
            .flatten(1)
        )


def logsnr(t):
    if not 0 < t < 1:
        raise ValueError("Extrapolation outside the open schedule")
    return math.log1p(-t) - math.log(t)


def extrapolation(times, older, last, now, cap):
    if not 0 < older < last < now < len(times) - 1:
        raise ValueError("Bad cache steps")
    a, b, c = [logsnr(float(times[i])) for i in (older, last, now)]
    return min(cap, max(0.0, (c - b) / (b - a)))


def feedback(prev, used, current, times, idx, coef):
    """Integrate the secant's estimate for the missed velocity into the current Euler interval."""
    assert 3 <= idx < len(times) - 1 and 0 <= coef <= 1
    a, b, c = [logsnr(float(times[i])) for i in (idx - 2, idx - 1, idx)]
    theta = (b - a) / (c - a)
    gain = (
        coef * float(times[idx - 1] - times[idx]) / float(times[idx] - times[idx + 1])
    )
    correction = torch.lerp(prev.float(), current.float(), theta).sub_(used).mul_(gain)
    correction[:, :1].zero_()
    stats = dict(
        theta=theta,
        gain=gain,
        relative=float(correction.norm() / current.float().norm().clamp_min(1.0e-8)),
    )
    if not math.isfinite(stats["relative"]):
        raise ArithmeticError("Invalid video correction")
    return (current.float() + correction).to(current), stats
