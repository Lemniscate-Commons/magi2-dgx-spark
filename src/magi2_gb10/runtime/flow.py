"""Original shifted Euler integration with optional video-only secant correction."""

import torch
from inference.pipeline import pipeline as pipe
from magi2_gb10.runtime.snapshot import feedback


@torch.no_grad()
def run(
    model,
    seq,
    video,
    audio,
    first_frame,
    steps,
    video_shift,
    audio_shift,
    cache,
    limit,
    schedule=None,
    *,
    solver="euler",
):
    if solver == "unipc2":
        from magi2_gb10.runtime import unipc

        return unipc.run_unipc2(
            model,
            seq,
            video,
            audio,
            first_frame,
            steps,
            video_shift,
            audio_shift,
            cache,
            limit,
            schedule=schedule,
        )
    if solver != "euler":
        raise ValueError(f"Unsupported solver: {solver}")
    if not 0 < limit <= steps:
        raise ValueError("Invalid diffusion grid")
    if schedule is None:
        schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    else:
        schedule = torch.as_tensor(schedule, dtype=torch.float32, device="cpu")
        if (
            schedule.shape != (steps + 1,)
            or schedule[0] != 1
            or schedule[-1] != 0
            or not bool((schedule[:-1] > schedule[1:]).all())
        ):
            raise ValueError("Invalid FP32 time grid")
    vt = pipe._shift(schedule, video_shift)
    at = pipe._shift(schedule, audio_shift)
    cache.times = vt.tolist()
    cache.video_rows = seq.V
    first = first_frame.to(video) if first_frame is not None else None
    cache.anchor_rows = 0 if first is None else seq.grid[1] * seq.grid[2]

    def hold(x):
        return x if first is None else torch.cat((first, x[:, 1:]), 1)

    active = used = None
    for i in range(limit):
        video = hold(video)
        ts = vt[i].repeat(video.shape[1])
        if first is not None:
            ts[0] = 0.0
        vv, va = seq.forward(model, video, ts, audio, audio_t=float(at[i]))
        if cache.cfg.enabled:
            row = cache.history[-1]
            if row["step"] != i:
                raise RuntimeError("MagCache history step mismatch")
            if row["skipped"]:
                if active is None or used is not None:
                    raise RuntimeError("Invalid MagCache skip transition")
                used = vv.clone()
            else:
                raw = vv
                if used is not None:
                    vv, row["feedback"] = feedback(
                        active, used, raw, vt, i, cache.cfg.feedback, anchored=first is not None
                    )
                    used = None
                active = raw.clone() if i + 1 in cache.cfg.allowed_steps else None
                del raw
        video = hold(video - vv * (vt[i] - vt[i + 1]).to(video.device))
        audio = audio - va * (at[i] - at[i + 1]).to(audio.device)
        del vv, va
    if used is not None:
        raise RuntimeError("Unresolved MagCache skip at end of trajectory")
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
