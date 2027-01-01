"""Read-only L0-L5 verification. Pin the receipt, revision and inventory out of band."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from magi2_gb10.runtime.delivery import RATE, align_pcm, bytes_hash, correlation, inspect_audio


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(root, name):
    root = Path(root).resolve(strict=True)
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file(), f"Missing or unsafe path: {name}")
    return path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(root, name):
    return json.loads(checked(root, name).read_bytes())


def check_window(base, actual, child, start, end):
    require(0 <= start < end <= len(base) and actual.shape == base.shape and
            actual.dtype == child.dtype == base.dtype, "Invalid child window")
    require(np.array_equal(base[:start], actual[:start]) and np.array_equal(base[end:], actual[end:])
            and np.array_equal(actual[start:end], child), "Child or parent bytes changed")


def validate_pts(times, fps, count):
    require(len(times) == count and all(b > a for a, b in zip(times, times[1:])) and
            all(abs(t - i / fps) <= 1e-6 for i, t in enumerate(times)),
            "Frame count or PTS mismatch")


def check_levels(audio, measured, samples):
    peak, level = measured["dbtp"], measured["lufs"]
    require(peak is None or math.isfinite(peak) and peak <= -1.5, "Unsafe AAC true peak")
    if audio["status"] == "silent":
        require(level is None and audio["source"]["lufs"] is None, "False silence")
    elif samples < 3 * RATE:
        require(audio["status"] == "short" and level is not None, "Short clip status")
    else:
        require(audio["status"] == "calibrated" and audio["target"] in (-14, -16, -18)
                and level is not None and abs(level - audio["target"]) <= .10, "Long clip LUFS")
        require(0 <= audio["limiter_db"] <= 3 and .95 <= audio["cor"] <= 1.000001, "Dynamics")


def compare_frame(source, decoded):
    src = source.astype(np.float32)
    dec = decoded.astype(np.float32)
    diff = np.abs(dec - src)
    mae = float(diff.mean())
    mse = float(np.mean((dec - src) ** 2))
    psnr = 100.0 if mse == 0.0 else min(100.0, 10.0 * math.log10((255.0 * 255.0) / mse))
    src_mean, dec_mean = float(src.mean()), float(dec.mean())
    src_std, dec_std = float(src.std()), float(dec.std())
    luma_diff = abs(dec_mean - src_mean)
    require(not (src_mean >= 12.0 and dec_mean < 4.0), "Decoded frame collapsed to black")
    require(not (src_std >= 8.0 and dec_std < 0.5 * src_std), "Decoded frame lost visual contrast")
    require(psnr >= 26.0 and mae <= 12.0 and luma_diff <= 8.0,
            f"Decoded frame diverged from source RGB (psnr={psnr:.2f}dB mae={mae:.2f} luma_diff={luma_diff:.2f})")
    return psnr, mae, luma_diff


def video_end(start, duration, last_duration, ticks_per_second, count, fps):
    from fractions import Fraction

    period = Fraction(ticks_per_second) / Fraction(fps)
    require(start == 0 and duration == count * period and last_duration == period,
            "Video track end or final-frame duration mismatch")


def inspect_video(path, rgb, fps, samples, *, legacy=False):
    import av
    require(rgb.ndim == 4 and rgb.dtype == np.uint8 and rgb.shape[3] == 3 and len(rgb) > 0,
            "Invalid reference RGB")
    shape = rgb.shape
    times = []
    pixels = hashlib.sha256()
    packets = hashlib.sha256()
    psnrs, maes, luma_diffs = [], [], []
    with av.open(str(path)) as file:
        require(len(file.streams) == 2 and len(file.streams.video) == len(file.streams.audio) == 1,
                "Unexpected stream layout")
        v, a = file.streams.video[0], file.streams.audio[0]
        require(v.codec_context.name == "h264" and a.codec_context.name == "aac" and
                a.codec_context.sample_rate == RATE and a.codec_context.channels == 2 and a.start_time == 0 and
                a.duration * a.time_base * RATE == samples, "Codec, start or AAC sample count")
        last = None
        for packet in file.demux(v):
            if not legacy and packet.size:
                require(packet.pts is not None and packet.duration is not None, "Missing video sample timing")
                if last is None or packet.pts > last[0]:
                    last = (packet.pts, packet.duration)
            packets.update(bytes(packet))
            for frame in packet.decode():
                idx = len(times)
                require(idx < shape[0], "Frame count or PTS mismatch")
                require((frame.height, frame.width) == tuple(shape[1:3]), "Encoded frame geometry")
                times.append(float(frame.pts * frame.time_base))
                if legacy:
                    arr = frame.to_ndarray(format="rgb24")
                else:
                    require(frame.colorspace == 1, "Expected BT.709 source matrix")
                    # Force the matrix transition. PyAV 16 otherwise leaves
                    # libswscale at 601 on some builds despite the 709 tag.
                    arr = frame.reformat(format="rgb24", src_colorspace="ITU709",
                                         dst_colorspace=0).to_ndarray()
                psnr, mae, luma_diff = compare_frame(rgb[idx], arr)
                psnrs.append(psnr)
                maes.append(mae)
                luma_diffs.append(luma_diff)
                pixels.update(arr.tobytes())
        if not legacy:
            require(last is not None and last[0] + last[1] == v.duration, "Invalid final video packet")
            video_end(v.start_time, v.duration, last[1], 1 / v.time_base, shape[0], fps)
    if not legacy:
        from magi2_gb10.runtime.exact_delivery import audio_packets

        audio_packets(path, samples)
    validate_pts(times, fps, shape[0])
    mean_psnr = float(np.mean(psnrs))
    min_psnr = float(min(psnrs))
    max_mae = float(max(maes))
    max_luma = float(max(luma_diffs))
    require(mean_psnr >= 30.0, f"Decoded video mean PSNR too low ({mean_psnr:.2f}dB)")
    return dict(decoded_sha256=pixels.hexdigest(), payload_sha256=packets.hexdigest(), pts=times,
                frames=shape[0], min_psnr_db=round(min_psnr, 4), mean_psnr_db=round(mean_psnr, 4),
                max_frame_mae=round(max_mae, 4), max_luma_diff=round(max_luma, 4))


def ranks(root, launch, pin):
    from magi2_gb10.runtime.job_spec import PROFILES

    rows = []
    schedules = []
    names = {f"result-rank{i}.json" for i in range(4)}
    require({p.name for p in root.glob("result-rank*.json")} == names, "Rank coverage")
    for i in range(4):
        row = read(root, f"result-rank{i}.json")
        require(isinstance(row, dict) and type(row.get("rank")) is int and row["rank"] == i,
                "Missing or duplicate rank")
        n = {"quality": 16, "draft": 10}.get(row.get("preset"))
        require(n and row.get("steps") == n and row.get("name") == launch["run_id"] and
                row.get("full_generation") is True and row.get("finite") is True, "Probe or wrong scope")
        require(row.get("socket_fallback") is False and row.get("ib_channels") == 136 and
                row.get("pswpout_delta") == row.get("resident_growth_bytes") == 0 and
                row["pinned_growth_bytes"] <= 0 and row["pinned_bytes"] >= 0 and
                row["rss_growth_bytes"] <= 5 * 2**30, "Transport or residency")
        require(row["weight_manifest_sha256"] == pin, "Weight mismatch")
        steps = read(root, f"steps-rank{i}.json")
        require(isinstance(steps, list) and all(isinstance(s, dict) and type(s.get("step")) is int for s in steps)
                and [s["step"] for s in steps] == list(range(n)), "Step sequence")
        profile = row.get("profile")
        draft = row["preset"] == "draft"
        solver, group = ("unipc2", "draft-u10") if draft else ("euler", "quality-e16")
        if profile != "v1.4":
            require(not draft, "Legacy profile cannot run draft")
            group = f"legacy-{profile}-euler-16"
        require(profile in PROFILES and row.get("solver") == solver and row.get("comparable_group") == group
                and type(row["steps"]) is int and row.get("step_schedule") is None, "Inconsistent schedule")
        cache = row.get("cache_steps", [] if draft else [6, 8, 10, 12])
        require(isinstance(cache, list) and all(type(v) is int and 0 <= v < n for v in cache)
                and len(cache) == len(set(cache)) and (not draft or not cache), "Invalid cache schedule")
        require(all(s.get("solver", solver) == solver and s.get("measured", True) is True
                    and type(s.get("skipped", False)) is bool
                    and (not s.get("skipped") or s["step"] in cache) for s in steps), "Solver or skip mismatch")
        schedules.append((cache, [s.get("skipped", False) for s in steps]))
        rows.append(row)
    require(all(item == schedules[0] for item in schedules), "Rank schedule mismatch")
    for field in ("profile", "preset", "solver", "steps", "comparable_group", "media_sha256"):
        require(all(row.get(field) == rows[0].get(field) for row in rows), "Rank mismatch: " + field)
    for key in ("generation_sha256", "execution_policy_sha256", "delivery_sha256",
                "video_sha256", "audio_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", rows[0][key]) and
                all(row[key] == rows[0][key] for row in rows), "Rank mismatch: " + key)
    return rows


def evidence(root, commit, pin, *, legacy=False):
    import imageio_ffmpeg
    import torch
    root = Path(root).resolve(strict=True)
    launch = read(root, "launch.json")
    require(re.fullmatch("[a-f0-9]{40}", commit) and launch["commit"] == commit and
            re.fullmatch("[a-f0-9]{64}", pin) and launch["weight_manifest_sha256"] == pin and
            launch["exit_codes"] == [0] * 4 and launch["run_id"], "Launch scope")
    rows = ranks(root, launch, pin)
    records = []
    if "launcher_sha256" in launch:
        require(len(launch["launcher_sha256"]) == 4, "Expected four launch records")
        for i, expected in enumerate(launch["launcher_sha256"]):
            name = f"launch-rank{i}.json"
            raw = checked(root, name).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == expected, "Launcher digest mismatch")
            meta = json.loads(raw)
            require(meta["rank"] == i and meta["session"] == launch["session"]
                    and meta["batch"] is launch["batch"] and meta["commit"] == commit
                    and meta["weight_manifest_sha256"] == pin and meta["exit_code"] == 0,
                    "Launcher metadata mismatch")
            bound = {f"{kind}-rank{i}.json": sha(checked(root, f"{kind}-rank{i}.json"))
                     for kind in ("result", "steps")}
            require(meta["jobs"].get(launch["run_id"]) == bound, "Unbound rank artifacts")
            records.append(name)
    a = read(root, "stage_a.json")
    c = read(root, "stage_c.json")
    require(re.fullmatch("[a-f0-9]{64}", a["prompt_sha256"]), "Prompt")
    if "media_sha256" in a or "media_sha256" in rows[0]:
        require(re.fullmatch("[a-f0-9]{64}", a.get("media_sha256", "")) and
                a["media_sha256"] == rows[0].get("media_sha256"), "Media identity")
    lat = torch.load(checked(root, "latents_opt.pt"), map_location="cpu", weights_only=True)
    for key in ("video", "audio"):
        x = lat[key].contiguous()
        require(torch.isfinite(x).all().item() and bytes_hash(x.view(torch.uint8).numpy()) ==
                rows[0][key + "_sha256"], "Latent bytes: " + key)
    fps = lat["fps"]
    require(fps in (12.5, 25), "Invalid rate")
    def array(name):
        return np.load(checked(root, name), mmap_mode="r", allow_pickle=False)
    rgb = array("output.rgb.npy")
    raw = array("output.pcm.npy")
    aligned = array("output.aligned.npy")
    audio = c["audio"]
    require(rgb.ndim == 4 and rgb.dtype == np.uint8 and rgb.shape[3] == 3 and
            len(rgb) == c["frames"] and audio["fps"] == fps and bytes_hash(rgb) == audio["rgb_sha256"],
            "RGB shape or encoder input")
    if a["anchored"]:
        require(c["frame0_replaced"] is True and bytes_hash(rgb[0]) == c["rgb_anchor_sha256"] ==
                a["rgb_anchor_sha256"] and re.fullmatch("[0-9a-f]{64}", a["source_sha256"]), "Anchor")
    samples = round(len(rgb) * RATE / fps)
    require(samples == c["samples"] == audio["samples"] and len(raw) == c["audio_samples_in"] and
            np.array_equal(align_pcm(raw, samples), aligned) and bytes_hash(aligned) == audio["aligned_sha256"],
            "PCM sample alignment")
    media = checked(root, "output.mp4")
    require(sha(media) == c["output_sha256"], "MP4 changed")
    integrity = inspect_video(media, rgb, fps, samples, legacy=legacy)
    decoded, levels = inspect_audio(imageio_ffmpeg.get_ffmpeg_exe(), media, samples)
    require(levels == audio["readback"] and bytes_hash(decoded) == audio["decoded_sha256"] and
            abs(correlation(aligned, decoded) - audio["cor"]) <= 1e-6, "AAC readback mismatch")
    check_levels(audio, levels, samples)
    window = None
    if "window" in launch:
        w = launch["window"]
        child, parent = array(w["child"]), array(w["parent"])
        check_window(parent, rgb, child, w["start"], w["end"])
        window = dict(child=bytes_hash(child), parent=bytes_hash(parent), start=w["start"], end=w["end"])
    files = ["launch.json", "stage_a.json", "stage_c.json", "latents_opt.pt", "output.rgb.npy",
             "output.pcm.npy", "output.aligned.npy", "output.mp4"]
    files.extend(records)
    files.extend(f"{kind}-rank{i}.json" for kind in ("steps", "result") for i in range(4))
    return dict(schema="1.4.1" if legacy else "1.5-bt709", l0=launch, l1=rows,
                l2=dict(shape=list(rgb.shape), frames=[bytes_hash(f) for f in rgb], window=window),
                l3=dict(raw_samples=len(raw), raw_sha256=bytes_hash(raw)),
                l4=dict(samples=samples, aligned_sha256=bytes_hash(aligned)),
                l5=dict(video=integrity, audio=audio, output_sha256=c["output_sha256"]),
                files={name: sha(checked(root, name)) for name in files})


def verify(root, name, digest, commit, pin):
    data = checked(root, name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "Receipt pin mismatch")
    receipt = json.loads(data)
    for file, expected in receipt["files"].items():
        require(sha(checked(root, file)) == expected, "Artifact changed: " + file)
    require(evidence(root, commit, pin, legacy=receipt.get("schema") == "1.4.1") == receipt,
            "Receipt facts disagree with evidence")
    return receipt


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--weight-sha256", required=True)
    return ap


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--receipt-sha256", required=True)
    args = cli.parse_args()
    verify(args.root, "receipt.json", args.receipt_sha256, args.commit, args.weight_sha256)
    print("PASS L0-L5")
