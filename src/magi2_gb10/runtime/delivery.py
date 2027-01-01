"""Bounded calibration from float PCM. Never feed compressed audio back to the encoder."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np

RATE = 44100
RAW = ["-f", "f32le", "-ac", "2", "-ar", str(RATE)]


def align_pcm(raw, count):
    if count <= 0 or raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
        raise ValueError("Invalid stereo PCM or duration")
    return np.pad(raw[:count], ((0, max(0, count - len(raw))), (0, 0)))


def bytes_hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def run(ff, args, samples=None):
    data = None if samples is None else np.ascontiguousarray(samples, dtype="<f4").tobytes()
    result = subprocess.run([ff, "-hide_banner", "-nostats", "-y", *args], input=data,
                            capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
    return result


def measure(ff, x):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Non-finite or empty audio")
    log = run(ff, [*RAW, "-i", "pipe:0", "-af", "loudnorm=I=-14:TP=-2:LRA=11:print_format=json",
                   "-f", "null", "-"], x).stderr
    info = json.loads(log[log.rindex(b"{"):log.rindex(b"}") + 1])
    def read(key):
        val = float(info["input_" + key])
        if val == -math.inf:
            return None
        if not math.isfinite(val):
            raise ValueError("Invalid loudness measurement")
        return val
    stats = dict(lufs=read("i"), dbtp=read("tp"), lra=read("lra"))
    if stats["dbtp"] is None and np.any(x):
        raise ValueError("Missing true peak for nonzero audio")
    return stats


def inspect_audio(ff, path, count):
    data = run(ff, ["-v", "error", "-i", str(path), "-map", "0:a:0", *RAW, "pipe:1"]).stdout
    decoded = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    if not count <= len(decoded) < count + 1024:
        raise ValueError(f"Invalid AAC duration: {len(decoded)} / {count}")
    effective = decoded[:count]
    return effective, measure(ff, effective)


def correlation(source, decoded):
    values = []
    for a, b in zip(source.T, decoded.T):
        if np.std(a) == 0:
            if np.max(np.abs(b)) > 1e-5:
                return 0.
            continue
        if np.std(b) == 0:
            return 0.
        values.append(float(np.corrcoef(a, b)[0, 1]))
    return min(values, default=1.)


def encode(ff, x, path, gain, ceiling):
    # A linked, fixed-ratio compressor handles high-crest programmes before the true-peak limiter.
    # Measure its output independently, so the limiter's peak reduction is observable.
    n = len(x)
    filters = [f"volume={gain:.7f}dB", "aresample=192000"]
    reduction = 0.
    compressor_peak = None
    if ceiling is not None:
        filters.append("acompressor=threshold=0.67:ratio=7:attack=0.01:release=0.06:knee=1.1:link=maximum:detection=peak")
        rendered = run(ff, [*RAW, "-i", "pipe:0", "-af", ",".join(filters),
                            "-f", "f32le", "pipe:1"], x).stdout
        x = np.frombuffer(rendered, "<f4").reshape(-1, 2)
        compressor_peak = 20 * math.log10(max(1e-12, float(np.max(np.abs(x)))))
        reduction = max(0., compressor_peak - ceiling)
        filters = [f"alimiter=limit={10**(ceiling/20):.9f}:attack=1:release=4:level=0:latency=1"]
    filters.extend(["aresample=44100", "apad", f"atrim=end_sample={n}", "asetpts=N/SR/TB"])
    run(ff, [*RAW[:-1], "192000" if ceiling is not None else str(RATE), "-i", "pipe:0",
             "-af", ",".join(filters), "-c:a", "aac", "-b:a", "320k", "-ar", str(RATE),
             "-movie_timescale", str(RATE), str(path)], x)
    return reduction, compressor_peak


def calibrate(ff, pcm, path, enabled):
    source = measure(ff, pcm)
    peak, level = source["dbtp"], source["lufs"]
    n = len(pcm)
    short = n < 3 * RATE
    if not enabled and peak is not None and peak > 0:
        warnings.warn(f"WARNING: raw peak {peak:.2f} dBTP exceeds 0, use --loudnorm", RuntimeWarning)
    status = ("unadjusted" if not enabled else "silent" if level is None else
              "short" if short else "calibrated")
    history = []
    targets = (-14, -16, -18) if status == "calibrated" else (None,)
    for target in targets:
        ceiling = -2.
        gain = 0.
        if target is not None:
            gain = target - level
        elif enabled and peak is not None:
            gain = min(0. if level is None else -14 - level, ceiling - peak)
        for _ in range(10):
            reduction, comp = encode(ff, pcm, path, gain, ceiling if target is not None else None)
            decoded, result = inspect_audio(ff, path, n)
            cor = correlation(pcm, decoded)
            trial = dict(target=target, gain_db=gain, ceiling=ceiling, limiter_db=reduction,
                         compressor_peak_db=comp, cor=cor, readback=result)
            history.append(trial)
            tp, loud = result["dbtp"], result["lufs"]
            if target is not None and (loud is None or reduction > 3 or cor < .95):
                break
            if enabled and tp is not None and tp > -1.5:
                if target is None:
                    gain -= tp + 2
                else:
                    ceiling -= tp + 1.8
                    gain += max(-2., min(2., target - loud))
                continue
            if target is not None and abs(loud - target) > .10:
                gain += max(-2., min(2., (target - loud) * 1.15))
                continue
            return dict(status=status, samples=n, short=short, source=source, readback=result,
                        target=target, limiter_db=reduction, cor=cor, attempts=history,
                        aligned_sha256=bytes_hash(pcm), decoded_sha256=bytes_hash(decoded))
    raise ValueError("refused: AAC calibration needs listening review: " + json.dumps(history))


def mux_verified(ff, frames, audio, fps, path, loudnorm):
    count, h, w, _ = frames.shape
    if len(audio) != round(count * RATE / fps):
        raise ValueError("PCM samples do not match video timeline")
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        aac = Path(temp) / "verified.m4a"
        result = calibrate(ff, audio, aac, loudnorm)
        tmp = Path(temp) / "staged.mp4"
        args = [ff, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                "-r", str(fps), "-i", "pipe:0", "-i", str(aac), "-map", "0:v", "-map", "1:a",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv",
                "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "14", "-preset", "slow",
                "-c:a", "copy", "-movie_timescale", str(RATE), "-movflags", "+faststart", str(tmp)]
        subprocess.run(args, input=memoryview(np.ascontiguousarray(frames)).cast("B"), check=True, timeout=360)
        final, readback = inspect_audio(ff, tmp, len(audio))
        if bytes_hash(final) != result["decoded_sha256"] or readback != result["readback"]:
            raise ValueError("AAC changed during MP4 mux")
        result.update(rgb_sha256=bytes_hash(frames), fps=fps, codec="libx264", crf=14, preset="slow")
        tmp.replace(path)
        return result
