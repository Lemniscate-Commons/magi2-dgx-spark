# SPDX-License-Identifier: Apache-2.0
"""Join two 189-frame renders without a frame-rate conversion or a drifting soundtrack."""
import argparse
import json
import math
from pathlib import Path
import re

from magi2_gb10.runtime import edit_media as io
from magi2_gb10.runtime.edit_media import require

RATE = 44100
SAMPLES = 3528
CUT = 188 * SAMPLES
SEGMENTS = (188, 187)
TRACKS = (("output.mp4", 12.5), ("output_25-twos.mp4", 25.0))


def timeline(frames, fps):
    require(tuple(frames) == (189, 189) and fps == 12.5, "Expected two 189-frame, 12.5 fps masters")
    return dict(contract="dual-hard-cut", segments=list(SEGMENTS), native_frames=375, twos_frames=750,
                seconds=30.0, cut_sample=CUT, pcm_samples=30*RATE, fps=12.5)


def preview_contract(shape, fps, preset):
    require(tuple(shape) in ((377, 896, 512, 3), (377, 512, 896, 3)) and fps == 12.5 and preset == "draft",
            "Expected 540p single-pass Draft")
    return dict(contract="single-pass-preview", native_frames=377, seconds=30.16, pcm_samples=377*SAMPLES)


def preview_inputs(shape, fps, raw_samples, aligned_samples, ranks):
    result = preview_contract(shape, fps, "draft")
    target = result["pcm_samples"]
    require(raw_samples >= target and aligned_samples == target, "Truncated preview or wrong PCM alignment")
    require(len(ranks) == 4 and all(type(r.get("rank")) is int and r["rank"] == i
            and r.get("full_generation") is True and r.get("finite") is True
            and type(r.get("pswpout_delta")) is int and r["pswpout_delta"] == 0
            and r.get("preset") == "draft" for i, r in enumerate(ranks)), "Incomplete preview rank evidence")
    return result


def inspect_preview(root):
    from magi2_gb10.runtime.delivery import bytes_hash
    from magi2_gb10.runtime.receipt import inspect_video

    rgb, pcm, _ = _load(root)
    paths = [root / f"result-rank{i}.json" for i in range(4)]
    require(set(root.glob("result-rank*.json")) == set(paths), "Expected exactly four preview ranks")
    ranks = [json.loads(p.read_bytes()) for p in paths]
    aligned = io.array(root/"output.aligned.npy")
    result = preview_inputs(rgb.shape, 12.5, len(pcm), len(aligned), ranks)
    require(aligned.dtype == pcm.dtype and aligned.shape == (len(aligned), 2)
            and bytes_hash(aligned) == bytes_hash(pcm[:len(aligned)]), "Preview PCM drift")
    inspect_video(root/"output.mp4", rgb, 12.5, len(aligned))
    return result


def fade_samples(ms):
    require(type(ms) is int and (ms == 0 or 10 <= ms <= 40), "Use 0 or 10..40 ms")
    return round(ms*RATE/1000)


def loudness(left, right):
    delta = None if left is None or right is None else round(right-left, 3)
    return dict(left_lufs=left, right_lufs=right, delta_lu=delta, warn=delta is None or abs(delta) > 1.5)


def cadence(pts, samples):
    require(pts and pts[0] in (-1024, 0) and samples > 0
            and pts == list(range(pts[0], samples, 1024)), "AAC packet timing")
    return dict(packets=len(pts), first=pts[0], last=pts[-1], stride=1024, final_samples=samples-pts[-1])


def audio_packets(media, samples):
    import av

    with av.open(str(media)) as av_file:
        a = av_file.streams.audio[0]
        require(a.time_base * RATE == 1 and a.duration == samples, "Audio stream duration")
        pts = []
        for packet in av_file.demux(a):
            if not packet.size:
                continue
            require(packet.pts is not None and packet.dts == packet.pts, "Missing AAC timestamps")
            pts.append(packet.pts)
    return cadence(pts, samples)


def _short_term(pcm):
    from imageio_ffmpeg import get_ffmpeg_exe
    from magi2_gb10.runtime.delivery import RAW, run

    require(len(pcm) == 3*RATE, "Short-term measurement requires three seconds")
    result = run(get_ffmpeg_exe(), [*RAW, "-i", "pipe:0", "-af",
                                   "ebur128=framelog=info", "-f", "null", "-"], pcm)
    records = re.findall(r"\bS:\s*([+-]?(?:\d+(?:\.\d*)?|inf))", result.stderr.decode(errors="replace"))
    require(records, "No EBU R128 short-term samples")
    value = float(records[-1])
    return value if math.isfinite(value) and value > -120 else None


def _load(root):
    import numpy as np

    name = "request.json" if (root / "request.json").is_file() else "stage_c.json"
    req = json.loads((root / name).read_bytes())
    fps = req.get("audio", {}).get("fps") if name == "stage_c.json" else req["fps"]
    rgb = io.array(root / "output.rgb.npy")
    pcm = io.array(root / "output.pcm.npy")
    require(fps == 12.5 and rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[-1] == 3
            and pcm.dtype == np.float32 and pcm.ndim == 2 and pcm.shape[1] == 2 and np.isfinite(pcm).all(),
            "Invalid rate or lossless sources")
    return rgb, pcm, {n: io.sha(root / n) for n in (name, "output.rgb.npy", "output.pcm.npy")}


def assemble(left, right, fade):
    import numpy as np

    a, p, lh = _load(left)
    b, q, rh = _load(right)
    timing = timeline((len(a), len(b)), 12.5)
    n = fade_samples(fade)
    rest = timing["pcm_samples"] - CUT
    require(len(p) >= CUT+n and len(q) >= rest and a.shape == b.shape, "Short or incompatible masters")
    rgb = np.concatenate((a[:SEGMENTS[0]], b[:SEGMENTS[1]]))
    pcm = np.concatenate((p[:CUT], q[:rest]))
    if n:
        # The unused left frame supplies the outgoing handle. Never shorten the timeline.
        ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        pcm[CUT:CUT+n] = (1-ramp)*p[CUT:CUT+n] + ramp*q[:n]
    meter = loudness(_short_term(pcm[CUT-3*RATE:CUT]), _short_term(pcm[CUT:CUT+3*RATE]))
    return rgb, pcm, dict(timeline=timing, sources=[lh, rh], fade_ms=fade, fade_samples=n, seam=meter)


def _views(rgb):
    import numpy as np

    for name, rate in TRACKS:
        yield name, rate, rgb if rate == 12.5 else np.repeat(rgb, 2, axis=0)


def _review(root, name, frames, rate, pcm, audio):
    review = io.readback(root, frames, pcm, rate, audio, name)
    review["aac"] = audio_packets(root / name, len(pcm))
    return review


def join(left, right, out, fade=0):
    import numpy as np

    with io.publish(out, left, right) as tmp:
        rgb, pcm, data = assemble(left, right, fade)
        np.save(tmp / "output.rgb.npy", rgb, allow_pickle=False)
        np.save(tmp / "output.pcm.npy", pcm, allow_pickle=False)
        data["delivery"] = {}
        for name, fps, frames in _views(rgb):
            audio = io.encode(tmp, frames, pcm, fps, name)
            data["delivery"][name] = _review(tmp, name, frames, fps, pcm, audio)
        pin = io.write_json(tmp / "delivery.json", data)
    return dict(pin=pin, seam=data["seam"], timeline=data["timeline"])


def verify(left, right, out, pin):
    from magi2_gb10.runtime.delivery import bytes_hash

    expected = io.pinned(out / "delivery.json", pin)
    rgb, pcm, data = assemble(left, right, expected["fade_ms"])
    for path, target in (("output.rgb.npy", rgb), ("output.pcm.npy", pcm)):
        actual = io.array(out / path)
        require(actual.shape == target.shape and actual.dtype == target.dtype
                and bytes_hash(actual) == bytes_hash(target), "Changed join input")
    data["delivery"] = {}
    for name, fps, frames in _views(rgb):
        audio = expected["delivery"][name]["audio"]
        data["delivery"][name] = _review(out, name, frames, fps, pcm, audio)
    require(data == expected, "Derived delivery mismatch")
    return data["timeline"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preview")
    check.add_argument("root", type=Path)
    build = commands.add_parser("join")
    build.add_argument("--fade-ms", type=int, default=0)
    audit = commands.add_parser("verify")
    audit.add_argument("--pin", required=True)
    for sub in (build, audit):
        for name in ("left", "right", "out"):
            sub.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args(argv)
    if args.command == "preview":
        result = inspect_preview(args.root)
    elif args.command == "join":
        result = join(args.left, args.right, args.out, args.fade_ms)
    else:
        result = verify(args.left, args.right, args.out, args.pin)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
