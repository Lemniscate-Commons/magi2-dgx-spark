# SPDX-License-Identifier: Apache-2.0
"""Paired audio-video UniPC2 (BH2 log-SNR) integrator for MAGI-2 rectified flow.

Both modalities share identical interior log-SNR increments with a constant
offset log(video_shift / audio_shift). First-frame anchoring is held externally
before each model evaluation and after each elementwise solver advance; if
future work introduces global state normalization or checkpoint resume, add
explicit internal frame-0 state masking.
"""

import math
import torch

NAME = "unipc2_bh2_logsnr"


def schedule(steps: int, shift: float = 7.0) -> torch.Tensor:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid paired flow schedule")
    if steps <= 2:
        tau = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64, device="cpu")
    else:
        edge = math.log(15.0)
        inner = torch.linspace(edge, -edge, steps - 1, dtype=torch.float64, device="cpu").sigmoid()
        tau = torch.empty(steps + 1, dtype=torch.float64, device="cpu")
        tau[0], tau[-1] = 1.0, 0.0
        tau[1:-1].copy_(inner)
    grid = tau.mul(shift).div(1.0 + (shift - 1.0) * tau).float()
    if not bool(torch.all(grid[:-1] > grid[1:])):
        raise ValueError("Non-decreasing sigma grid")
    return grid


def coupled_audio_sigma(sigma_v: float, video_shift: float = 7.0, audio_shift: float = 3.0) -> tuple[float, float]:
    if not all(math.isfinite(x) for x in (sigma_v, video_shift, audio_shift)) or min(video_shift, audio_shift) <= 0:
        raise ValueError("Non-finite or invalid sigma/shift")
    s = min(1.0, max(0.0, float(sigma_v)))
    inv = video_shift - (video_shift - 1.0) * s
    base = min(1.0, max(0.0, s / max(1.0e-8, inv)))
    den = 1.0 + (audio_shift - 1.0) * base
    return (audio_shift * base / max(den, 1.0e-8), audio_shift * video_shift / max((inv * den) ** 2, 1.0e-8))


def paired_grid(steps: int, video_shift: float, audio_shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    vt = schedule(steps, video_shift)
    at = torch.tensor(
        [coupled_audio_sigma(s, video_shift, audio_shift)[0] for s in vt.tolist()],
        dtype=torch.float64,
        device="cpu",
    )
    return vt, at


class UniPC2:
    """Independent BH2 integrator with float32 multistep state and explicit endpoints."""

    def __init__(self):
        self.state = {}

    def reset(self) -> None:
        self.state.clear()

    @torch.no_grad()
    def advance(self, x: torch.Tensor, velocity: torch.Tensor, sigma: float, target: float) -> torch.Tensor:
        sigma_f, next_sigma = float(sigma), float(target)
        if not 0.0 <= next_sigma < sigma_f <= 1.0:
            raise ValueError("Expected 1 >= sigma > next >= 0")
        if x.shape != velocity.shape or velocity.device != x.device:
            raise ValueError("State mismatch")
        y = x.float()
        estimate = y - velocity.float() * sigma_f
        if not next_sigma:
            self.reset()
            return estimate
        prev = self.state if sigma_f != 1.0 else {}
        if prev:
            delta = estimate - prev["estimate"]
            correction = prev["remainder"] + delta * prev["factor"]
            y = prev["linear"] + correction * prev["gap"]
        ratio = next_sigma / sigma_f
        gap = 1.0 - ratio
        linear = y * ratio + estimate * gap
        if sigma_f == 1.0:
            self.reset()
            return linear
        width = math.log(((1.0 - next_sigma) * sigma_f) / (next_sigma * (1.0 - sigma_f)))
        factor = 0.5
        remainder = 0.0
        result = linear
        if prev:
            r = -prev["width"] / width
            phi = math.expm1(-width)
            p = phi / (-width) - 1.0
            c1 = p / phi
            c2 = (2.0 * p / (-width) - 1.0) / phi
            gain = (c2 - c1) / (r - 1.0)
            slope = (prev["estimate"] - estimate) / r
            result = linear + slope * (gap * 0.5)
            remainder = slope * gain
            factor = c1 - gain
        self.state = dict(
            linear=linear,
            estimate=estimate,
            gap=gap,
            width=width,
            remainder=remainder,
            factor=factor,
        )
        return result


@torch.no_grad()
def run_unipc2(
    model,
    seq,
    video,
    audio,
    first_frame,
    steps: int,
    video_shift: float,
    audio_shift: float,
    cache,
    limit: int,
    schedule=None,
):
    if not 0 < limit <= steps:
        raise ValueError("Invalid diffusion grid")
    if cache.cfg.enabled or cache.cfg.allowed_steps or cache.history or schedule is not None:
        raise RuntimeError("Paired UniPC2 integration requires empty MagCache policy and native log-SNR grid")
    vt, at = paired_grid(steps, float(video_shift), float(audio_shift))
    vs, aus = UniPC2(), UniPC2()
    video = video.float()
    audio = audio.float()
    first = None if first_frame is None else first_frame.to(video)

    def hold(x):
        return x if first is None else torch.cat((first, x[:, 1:]), dim=1)

    cache.video_rows = seq.V
    cache.anchor_rows = seq.grid[1] * seq.grid[2] if first is not None else 0
    cache.times = vt.tolist()
    try:
        for i in range(limit):
            video = hold(video)
            time_v = vt[i].repeat(video.shape[1])
            if first is not None:
                time_v[0] = 0.0
            vv, va = seq.forward(model, video, time_v, audio, audio_t=float(at[i]))
            video = hold(vs.advance(video, vv, vt[i], vt[i + 1]))
            audio = aus.advance(audio, va, at[i], at[i + 1])
            del vv, va
        if limit == steps and (vs.state or aus.state or cache.history):
            raise RuntimeError("UniPC2 solver state not empty at terminal step")
    finally:
        vs.reset()
        aus.reset()
    return video, audio
