# SPDX-License-Identifier: Apache-2.0
"""Reversible replacement of one hard-cut shot at 12.5 fps. All ends are exclusive."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

from magi2_gb10.runtime import cond_cache
from magi2_gb10.runtime import edit_media as io
from magi2_gb10.runtime.edit_media import require

ORIGINALS = ("output.rgb.npy", "output.pcm.npy", "output.aligned.npy", "output.mp4")
POLICIES = ("keep_master", "crossfade_window")
FPS = 12.5
PER_FRAME = 3528
ASPECTS = ("9:16", "16:9", "4:3", "3:4", "1:1", "21:9")


def validate_aspect(aspect, width, height):
    require(aspect in ASPECTS and min(width, height) > 0, "Unsupported aspect or frame size")
    w, h = map(int, aspect.split(":"))
    require((w > h, w < h) == (width > height, width < height), "Master orientation differs from --aspect")


def launcher(explicit=None):
    repo = os.environ.get("MAGI2_REPO")
    if explicit is not None:
        path = Path(explicit).expanduser()
    else:
        root = Path(repo).expanduser() if repo else Path(__file__).resolve().parents[3]
        path = root / "scripts" / "run_unified.sh"
    require(path.is_file(), "Supply --launcher PATH to run_unified.sh or set MAGI2_REPO to a source checkout")
    return path.resolve()


def windows(count, start, end, cuts, tolerance=0):
    require(all(type(i) is int for i in (count, start, end, tolerance, *cuts))
            and 0 <= start < end <= count and tolerance >= 0 and list(cuts) == sorted(set(cuts))
            and all(0 <= c <= count for c in cuts), "Invalid cut list or request")

    def snap(x):
        near = [c for c in cuts if abs(c - x) <= tolerance]
        require(len(near) == 1, "Missing or ambiguous hard cut")
        return near[0]

    a, b = snap(start), snap(end)
    require(0 < b - a < count and not any(a < c < b for c in cuts), "Choose one hard-cut shot")
    generated = 4 * ((b - a + 3) // 4) + 1
    return dict(requested=[start, end], gen_window=[a, a + generated], writeback_window=[a, b],
                cuts=list(cuts), tolerance=tolerance, frames=count)


def seeds(text):
    tokens = text.split(",")
    require(all(re.fullmatch("[0-9]+", x) for x in tokens), "Use comma-separated seed numbers")
    values = [int(s) for s in tokens]
    require(len(set(values)) == len(values) and max(values) < 2**63, "Duplicate or invalid seed")
    return values


def request_id(spec):
    require(cond_cache.supported(spec), "Reroll accepts image references only")
    data = {k: spec[k] for k in ("prompt", "fps", "seconds", "width", "height", "frames", "seed",
                                 "resolution", "aspect_ratio")}
    data.update(anchor=io.sha(spec["image"]) if spec.get("image") else None,
                references=[io.sha(row["image_path"]) for row in spec["reference_groups"]])
    return cond_cache.digest(data)


def verify_bytes(parent, actual, child, start, end, stride, expected_pcm, pcm):
    def logical_bytes(x):
        # Raw stereo may be a transposed channel-major view. Keep the samples
        # bitwise intact, including signed zero, in frame / sample index order.
        view = memoryview(x)
        return view.cast("B") if view.c_contiguous else memoryview(view.tobytes(order="C"))

    a, b, c = (logical_bytes(x) for x in (parent, actual, child))
    require(stride > 0 and len(a) == len(b) and len(a) % stride == 0
            and 0 <= start < end <= len(a) // stride, "RGB extent")
    left, right = start * stride, end * stride
    require(a[:left] == b[:left] and a[right:] == b[right:], "Changed RGB outside shot")
    require(b[left:right] == c[:right-left], "Wrong child pixels")
    require(logical_bytes(expected_pcm) == logical_bytes(pcm), "Changed PCM sample")


def recovery(master):
    return dict(schema="reroll-rollback-1", master=str(master.resolve(strict=True)),
                files={n: io.sha(master / n) for n in ORIGINALS})


def rollback(manifest, pin, out):
    record = io.pinned(manifest, pin)
    master = Path(record["master"])
    require(recovery(master) == record, "Master changed")
    with io.publish(out, master) as staged:
        for name in ORIGINALS:
            shutil.copyfile(master / name, staged / name)
        require(recovery(staged)["files"] == record["files"], "Restore error")
    return record["files"]


def batch_args(plan, run_id, preset, inventory, pin):
    require(re.fullmatch("[a-zA-Z0-9_-]+", run_id) and preset in ("draft", "quality"), "Invalid batch")
    return ["--run-id", run_id, "--profile", "v1.4", "--preset", preset, "--jobs", str(plan / "jobs.json"),
            "--weight-manifest", str(inventory), "--weight-sha256", pin, "--save-artifacts", "--loudnorm",
            "--cond-cache-dir", str(plan.parent / (plan.name + "-conditioning"))]


def plan(args):
    from PIL import Image

    master, out = args.master.resolve(strict=True), args.out.resolve()
    source = io.source(master, args.master_pin)
    require(source["l5"]["audio"]["fps"] == FPS, "Use a native 12.5 fps master")
    rgb = io.array(master / "output.rgb.npy")
    w = windows(len(rgb), args.start, args.end, args.cuts, args.snap)
    a, z = w["gen_window"]
    frames = z - a
    h, width = rgb.shape[1:3]
    validate_aspect(args.aspect, width, h)
    if args.job_id is not None:
        require(len(args.seeds) == 1 and re.fullmatch("[a-zA-Z0-9_-]+", args.job_id),
                "--job-id requires exactly one seed and a path-safe identifier")
    refs = [{"image_path": str(p.resolve(strict=True))} for p in args.ref_image]
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    require(prompt.strip() and (not args.fade_ms or args.audio_policy == "crossfade_window"),
            "Supply a prompt and an explicit audio policy for a fade")
    with io.publish(out, master) as work:
        anchor = None
        if not args.no_frame0_anchor:
            anchor = work / "anchor.png"
            Image.fromarray(rgb[a]).save(anchor)
        jobs = []
        expected = {}
        for seed in args.seeds:
            name = args.job_id or f"shot_{a}_{seed}"
            row = dict(id=name, prompt=prompt, resolution=args.resolution, aspect_ratio=args.aspect,
                       width=width, height=h, frames=frames, seconds=frames/FPS, fps=FPS, seed=seed,
                       image=str(anchor) if anchor else None, reference_groups=refs, enhance_prompt=False)
            expected[name] = dict(request_sha256=request_id(row), seed=seed)
            row["image"] = str(out / anchor.name) if anchor else None
            jobs.append(row)
        job_pin = io.write_json(work / "jobs.json", jobs)
        record = dict(schema="reroll-plan-1", master=str(master), master_pin=args.master_pin,
                      master_files=recovery(master)["files"], windows=w, fps=FPS,
                      audio_policy=args.audio_policy, fade_ms=(args.fade_ms or 20)
                      if args.audio_policy == "crossfade_window" else 0, anchor=bool(anchor),
                      jobs_sha256=job_pin, candidates=expected)
        return io.write_json(work / "plan.json", record)


def checked_plan(work, pin):
    plan_data = io.pinned(work / "plan.json", pin)
    rows = io.pinned(work / "jobs.json", plan_data["jobs_sha256"])
    require(plan_data["schema"] == "reroll-plan-1" and plan_data["fps"] == FPS
            and plan_data["audio_policy"] in POLICIES, "Unexpected plan contract")
    w = plan_data["windows"]
    require(w == windows(w["frames"], *w["requested"], w["cuts"], w["tolerance"]), "Window contract")
    require([row["id"] for row in rows] == list(dict.fromkeys(row["id"] for row in rows))
            and set(plan_data["candidates"]) == {row["id"] for row in rows}, "Candidate mismatch")
    for row in rows:
        expected = plan_data["candidates"][row["id"]]
        try:
            actual = request_id(row)
        except (OSError, KeyError, TypeError) as exc:
            raise ValueError("Missing or invalid planned media") from exc
        require(expected["seed"] == row["seed"] and expected["request_sha256"] == actual
                and bool(row.get("image")) == plan_data["anchor"], "Planned media or request changed")
    return plan_data


def _audio(record, parent, child):
    import numpy as np

    if record["audio_policy"] == "keep_master":
        require(record["fade_ms"] == 0, "Unexpected fade")
        return parent
    require(record["audio_policy"] == "crossfade_window" and 10 <= record["fade_ms"] <= 40,
            "Invalid audio policy")
    a, b = (x * PER_FRAME for x in record["windows"]["writeback_window"])
    fade = round(record["fade_ms"] * 44.1)
    require(b <= len(parent) and 2 * fade <= b-a <= len(child), "Insufficient source audio")
    mix = parent.copy()
    mix[a:b] = child[:b-a]
    t = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    for region, weight in ((slice(a, a+fade), t), (slice(b-fade, b), t[::-1])):
        mix[region] = (1-weight)*parent[region] + weight*mix[region]
    return mix


def _inputs(work, pin, child, child_pin):
    plan_data = checked_plan(work, pin)
    master = Path(plan_data["master"])
    base = io.source(master, plan_data["master_pin"])
    take = io.source(child, child_pin)
    name = take["l0"]["run_id"]
    require(name in plan_data["candidates"] and take["l5"]["audio"]["fps"] == FPS
            and base["l5"]["audio"]["fps"] == FPS, "Unexpected source or timebase")
    import json

    info = json.loads((child / "stage_a.json").read_bytes())
    require(info.get("reroll_request_sha256") == plan_data["candidates"][name]["request_sha256"]
            and info.get("anchored") is plan_data["anchor"], "Wrong generation request")
    require(recovery(master)["files"] == plan_data["master_files"], "Master changed")
    rgb, insert = (io.array(root / ORIGINALS[0]) for root in (master, child))
    a, z = plan_data["windows"]["gen_window"]
    require(rgb.shape[0] == plan_data["windows"]["frames"] and insert.shape == (z-a, *rgb.shape[1:]),
            "Child or parent geometry")
    if plan_data["anchor"]:
        require(rgb[a].tobytes() == insert[0].tobytes(), "First frame differs from master")
    original = io.array(master / ORIGINALS[1])
    pcm = _audio(plan_data, original, io.array(child / ORIGINALS[2]))
    links = dict(plan=str(work.resolve()), plan_pin=pin, master=plan_data["master_pin"],
                 child=str(child.resolve()), child_pin=child_pin, job=name)
    binding = dict(master=base["l0"], child=take["l0"], request=plan_data["candidates"][name],
                   master_ranks=base["l1"], child_ranks=take["l1"])
    return plan_data, links, binding, rgb, insert, pcm


def _evidence(root, inputs, audio, *, legacy=False):
    from magi2_gb10.runtime.delivery import align_pcm, bytes_hash

    record, links, binding, rgb, take, expected = inputs
    a, b = record["windows"]["writeback_window"]
    new, pcm, aligned = (io.array(root / n) for n in ORIGINALS[:3])
    require(new.shape == rgb.shape and new.dtype == rgb.dtype and expected.dtype == pcm.dtype
            and expected.shape == pcm.shape, "Changed array header")
    verify_bytes(rgb, new, take, a, b, rgb[0].nbytes, expected, pcm)
    if record["audio_policy"] == "keep_master":
        require(io.sha(root / ORIGINALS[1]) == record["master_files"][ORIGINALS[1]], "PCM file differs")
    timeline = align_pcm(pcm, len(rgb)*PER_FRAME)
    require(timeline.dtype == aligned.dtype and timeline.shape == aligned.shape
            and bytes_hash(timeline) == bytes_hash(aligned), "PCM alignment mismatch")
    rollback_pin = io.sha(root / "rollback.json")
    require(io.pinned(root / "rollback.json", rollback_pin) == recovery(Path(record["master"])),
            "Rollback not bound to this master")
    from magi2_gb10.runtime.shot_review import seams

    details = {} if legacy else {"seam": seams(new, a, b)}
    return dict(schema="derived-reroll-1" if legacy else "derived-reroll-2", l0=links, l1=binding, **details,
                l2=dict(windows=record["windows"], rgb=bytes_hash(new), child=bytes_hash(new[a:b]),
                        prefix=bytes_hash(new[:a]) if a else None,
                        suffix=bytes_hash(new[b:]) if b < len(new) else None, outside_modified_bytes=0),
                l3=dict(raw=bytes_hash(pcm), samples=len(pcm), policy=record["audio_policy"],
                        fade_ms=record["fade_ms"], master_file=record["master_files"][ORIGINALS[1]]),
                l4=dict(aligned=bytes_hash(aligned), samples=len(aligned)),
                l5=io.readback(root, new, aligned, FPS, audio), rollback_sha256=rollback_pin,
                files={p: io.sha(root / p) for p in ORIGINALS})


def splice(work, pin, child, child_pin, out):
    import numpy as np
    from magi2_gb10.runtime.delivery import align_pcm

    inputs = _inputs(work, pin, child, child_pin)
    record, _, _, rgb, take, pcm = inputs
    master = Path(record["master"])
    a, b = record["windows"]["writeback_window"]
    with io.publish(out, master, child, work) as root:
        original = recovery(master)
        rollback_pin = io.write_json(root / "rollback.json", original)
        shutil.copyfile(master / ORIGINALS[0], root / ORIGINALS[0])
        new = np.load(root / ORIGINALS[0], mmap_mode="r+", allow_pickle=False)
        new[a:b] = take[:b-a]
        new.flush()
        if record["audio_policy"] == "keep_master":
            shutil.copyfile(master / ORIGINALS[1], root / ORIGINALS[1])
        else:
            np.save(root / ORIGINALS[1], pcm, allow_pickle=False)
        aligned = align_pcm(pcm, len(rgb)*PER_FRAME)
        np.save(root / ORIGINALS[2], aligned, allow_pickle=False)
        audio = io.encode(root, new, aligned, FPS)
        del new
        proof = _evidence(root, inputs, audio)
        issued = io.write_json(root / "receipt.json", proof)
    return dict(receipt_sha256=issued, rollback_sha256=rollback_pin, seam=proof["seam"])


def verify(root, pin):
    proof = io.pinned(root / "receipt.json", pin)
    links = proof["l0"]
    inputs = _inputs(Path(links["plan"]), links["plan_pin"], Path(links["child"]), links["child_pin"])
    legacy = proof.get("schema") == "derived-reroll-1"
    require(proof == _evidence(root, inputs, proof["l5"]["audio"], legacy=legacy), "Derived receipt mismatch")
    return proof


def review(master, pin, candidates, out):
    from magi2_gb10.runtime.shot_review import compare

    require(2 <= len(candidates) <= 4, "Review needs two to four candidates")
    require(len({p for _, p in candidates}) == len(candidates), "Duplicate candidate")
    base = io.source(master, pin)
    pairs = []
    for directory, token in candidates:
        candidate = Path(directory)
        result = verify(candidate, token)
        require(result["l0"]["master"] == pin and result["l1"]["master"] == base["l0"],
                "Candidate belongs to a different master")
        pairs.append((candidate, token, result))
    return compare(master, pin, pairs, out)


def main(argv=None):
    import json

    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    make = sub.add_parser("plan")
    make.add_argument("--master", type=Path, required=True)
    make.add_argument("--master-pin", required=True)
    make.add_argument("--prompt", type=Path, required=True)
    make.add_argument("--ref-image", type=Path, action="append", default=[])
    make.add_argument("--resolution", choices=("540p", "720p"), required=True)
    make.add_argument("--aspect", choices=ASPECTS, default="9:16")
    make.add_argument("--job-id")
    make.add_argument("--start", type=int, required=True)
    make.add_argument("--end", type=int, required=True, help="Exclusive end")
    make.add_argument("--cuts", type=lambda s: list(map(int, s.split(","))), required=True)
    make.add_argument("--snap", type=int, default=0, help="Tolerance in frames, rejects multiple matches")
    make.add_argument("--seeds", type=seeds, default="121,2027,3031")
    make.add_argument("--no-frame0-anchor", action="store_true")
    make.add_argument("--audio-policy", choices=POLICIES, required=True)
    make.add_argument("--fade-ms", type=int, choices=range(10, 41))
    batch = sub.add_parser("batch")
    batch.add_argument("--run-id", required=True)
    batch.add_argument("--launcher", type=Path)
    view = sub.add_parser("review")
    view.add_argument("--master", type=Path, required=True)
    view.add_argument("--master-pin", required=True)
    view.add_argument("--candidate", action="append", nargs=2, metavar=("DIRECTORY", "PIN"), required=True)
    batch.add_argument("--weight-manifest", type=Path, required=True)
    batch.add_argument("--weight-sha256", required=True)
    batch.add_argument("--preset", choices=("draft", "quality"), default="draft")
    edit = sub.add_parser("splice")
    edit.add_argument("--child", type=Path, required=True)
    edit.add_argument("--child-pin", required=True)
    for cmd in (batch, edit):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--plan-pin", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--root", type=Path, required=True)
    check.add_argument("--receipt-pin", required=True)
    undo = sub.add_parser("rollback")
    undo.add_argument("--manifest", type=Path, required=True)
    undo.add_argument("--rollback-pin", required=True)
    for cmd in (make, edit, undo, view):
        cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "plan":
        result = dict(plan_sha256=plan(args))
    elif args.action == "batch":
        checked_plan(args.plan, args.plan_pin)
        flags = batch_args(args.plan.resolve(), args.run_id, args.preset, args.weight_manifest, args.weight_sha256)
        script = launcher(args.launcher)
        subprocess.run(["bash", str(script), *flags], check=True)
        return
    elif args.action == "splice":
        result = splice(args.plan, args.plan_pin, args.child, args.child_pin, args.out)
    elif args.action == "verify":
        proof = verify(args.root, args.receipt_pin)
        result = dict(proof["l2"], seam=proof.get("seam"))
    elif args.action == "review":
        result = review(args.master, args.master_pin, args.candidate, args.out)
    else:
        result = rollback(args.manifest, args.rollback_pin, args.out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
