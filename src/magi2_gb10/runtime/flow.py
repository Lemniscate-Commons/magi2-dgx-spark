"""Original shifted Euler integration with optional video-only secant correction."""

import torch
from inference.pipeline import pipeline as pipe
from magi2_gb10.runtime.snapshot import feedback


@torch.no_grad()
def run(
    model, seq, video, audio, first_frame, steps, video_shift, audio_shift, cache, limit
):
    if not 0 < limit <= steps == 16 or first_frame is None:
        raise ValueError("Unexpected diffusion grid or unanchored video")
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    vt = pipe._shift(schedule, video_shift)
    at = pipe._shift(schedule, audio_shift)
    cache.times = vt.tolist()
    cache.video_rows = seq.V
    cache.anchor_rows = seq.grid[1] * seq.grid[2]
    first = first_frame.to(video)

    def hold(x):
        return torch.cat((first, x[:, 1:]), 1)

    active = used = None
    for i in range(limit):
        video = hold(video)
        ts = vt[i].repeat(video.shape[1])
        ts[0] = 0.0
        vv, va = seq.forward(model, video, ts, audio, audio_t=float(at[i]))
        if cache.cfg.enabled:
            row = cache.history[-1]
            assert row["step"] == i
            if row["skipped"]:
                assert active is not None and used is None
                used = vv.clone()
            else:
                raw = vv
                if used is not None:
                    vv, row["feedback"] = feedback(
                        active, used, raw, vt, i, cache.cfg.feedback
                    )
                    used = None
                active = raw.clone() if i + 1 in cache.cfg.allowed_steps else None
                del raw
        video = hold(video - vv * (vt[i] - vt[i + 1]).to(video.device))
        audio = audio - va * (at[i] - at[i + 1]).to(audio.device)
        del vv, va
    assert used is None
    return video, audio


def weight_groups(net):
    counts = {}
    for key, v in net.state_dict().items():
        if not key.startswith("block.layers."):
            tag = "adapters"
        elif ".mhc_" in key:
            tag = "mhc"
        elif int(key.split(".")[2]) in (0, 1, 38, 39):
            tag = "dense." + ("mlp" if ".mlp." in key else "attn")
        elif ".router." in key:
            tag = "router"
        elif ".moe_mlp." in key:
            tag = "experts"
        elif ".split_linear." in key:
            tag = "split"
        elif ".attention." in key:
            tag = "attn"
        elif ".merge_linear." in key:
            tag = "merge"
        elif ".shared_" in key:
            tag = "shared"
        elif ".modality_" in key:
            tag = "modality"
        else:
            tag = "other"
        counts[tag] = counts.get(tag, 0) + v.nbytes
    return counts
