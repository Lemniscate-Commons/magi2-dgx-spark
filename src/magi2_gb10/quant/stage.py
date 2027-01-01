"""Build one rank on local storage from a complete, mounted source tree."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

from magi2_gb10.paths import CONFIG, MODEL, SOURCE as ROOT
from magi2_gb10.quant.manifest import PINS, sha, verify

SPLIT = "split_linear_bf16.safetensors"
DENSE = "shared_dense_mxfp8.safetensors"
LAYERS = range(2, 38)
QSIZE = 13050760408


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def shard(i):
    return f"base/model-{i:05d}-of-00041.safetensors"


def layer(l):
    return f"quant_46/layer_{l:02d}"


def expert(r):
    return f"rank{r}_moe_nvfp4.safetensors"


def header(p):
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        require(0 < n < 16_000_000, p)
        h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        end = 0
        for k, t in sorted(h.items(), key=lambda it: it[1]["data_offsets"]):
            a, b = t["data_offsets"]
            require(
                a == end
                and b - a == math.prod(t["shape"]) * {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}[t["dtype"]],
                k,
            )
            end = b
        require(8 + n + end == os.fstat(f.fileno()).st_size, p)
        return h, 8 + n


def _sync_parent(path):
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def durable_move(src, dst):
    """Publish only on the same file system. Never replace another completed file."""
    require(src.is_file() and not src.is_symlink(), src)
    with src.open("r+b") as f:
        os.fsync(f.fileno())
    os.link(src, dst)
    _sync_parent(dst)
    src.unlink()
    _sync_parent(src)


def seal(l, deep=False, *, source=None, packed=None):
    require(l in LAYERS, "Unexpected layer")
    p = packed if packed is not None else ROOT / layer(l)
    path = p / "manifest.json"
    require(not p.is_symlink() and path.is_file() and not path.is_symlink(), path)
    m = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(m, dict) and {"format", "world_size", "layer", "source_shard", "source_size",
            "audit_nvfp4", "audit_mxfp8", "min_nvfp4_cos", "min_mxfp8_cos", "files"} <= m.keys(), path)
    s = shard(l + 2)
    require(
        (m["format"], m["world_size"], m["layer"], m["source_shard"], m["source_size"])
        == ("magi2_sm121_46_nvfp4_mxfp8_v1", 4, l, Path(s).name, PINS[s][0]),
        p,
    )
    raw = source if source is not None else ROOT / s
    require(raw.is_file() and raw.name == Path(s).name and raw.stat().st_size == m["source_size"], s)
    if deep:
        verify(raw, s)
    if "experts_checked_per_projection" in m:
        require(m["experts_checked_per_projection"] == 1024, "Incomplete all-expert audit")
        require(set(m["audit_nvfp4"]) == {f"rank{rank}.{tag}" for rank in range(4)
                for tag in ("W_gate_up", "W_down")}, "Wrong expert audit keys")
    for typ, limit in (("nvfp4", 0.985), ("mxfp8", 0.998)):
        vals = list(m["audit_" + typ].values())
        require(
            len(vals) == 8
            and all(type(v) in (int, float) and math.isfinite(v) and limit <= v <= 1.000001 for v in vals)
            and type(m["min_" + typ + "_cos"]) in (int, float)
            and m["min_" + typ + "_cos"] == min(vals),
            p,
        )
    require(set(m["files"]) == {DENSE, *(expert(r) for r in range(4))}, p)
    for k, v in m["files"].items():
        f = p / k
        require(
            not f.is_symlink() and f.is_file() and f.stat().st_size == v["size"] == quant_size(l, k)
            and re.fullmatch("[0-9a-f]{64}", v["sha256"]), f
        )
        if deep:
            require(sha(f) == v["sha256"], f)
    return m


def quant_size(l, k):
    return (391107296 + 32 * (l >= 10)) if k == DENSE else (1811948264 + 8 * (l >= 10))


def split_header(l):
    key = f"block.layers.{l}.mlp.split_linear.weight"
    h = json.dumps(
        {key: dict(dtype="BF16", shape=[8192, 6144], data_offsets=[0, 100663296])}, separators=(",", ":")
    ).encode()
    h += b" " * (-len(h) % 8)
    return key, struct.pack("<Q", len(h)) + h


def extract(l):
    seal(l, deep=True)
    src = ROOT / shard(l + 2)
    dst = ROOT / layer(l) / SPLIT
    key, pre = split_header(l)
    h, off = header(src)
    info = h[key]
    require(info["shape"] == [8192, 6144] and info["dtype"] == "BF16", key)
    with src.open("rb") as f:
        f.seek(off + info["data_offsets"][0])
        digest = hashlib.sha256(pre)
        exists = dst.exists()
        tmp = None
        try:
            with (
                tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".tmp", delete=False)
                if not exists
                else open(os.devnull, "wb") as w
            ):
                if not exists:
                    tmp = Path(w.name)
                w.write(pre)
                for _ in range(24):
                    buf = f.read(4194304)
                    require(len(buf) == 4194304, "short split read")
                    digest.update(buf)
                    if not exists:
                        w.write(buf)
                if not exists:
                    w.flush()
                    os.fsync(w.fileno())
            test = dst if exists else tmp
            require(sha(test) == digest.hexdigest() and list(header(test)[0]) == [key], test)
            if not exists:
                durable_move(test, dst)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return dict(layer=l, bytes=dst.stat().st_size, sha256=digest.hexdigest(), reused=exists)


def schema(r):
    def fields(rel):
        return {k: [t["dtype"], t["shape"]] for k, t in header(ROOT / rel)[0].items()}

    raw = {}
    packed = {}
    for i in range(1, 42):
        if (i - 1) % 4 != r:
            continue
        h = fields(shard(i))
        raw.update(h)
        if i not in range(4, 40):
            packed.update(h)
            continue
        p = Path(layer(i - 2))
        seal(i - 2)
        packed.update(fields(p / DENSE))
        local = fields(p / expert(0))
        for j in range(1, 4):
            require(fields(p / expert(j)) == local, p)
        packed.update(local)
    return raw, packed


def verify_encoder(deep=True):
    """Pin the index *and* all of the shards the TP packer will open."""
    folder = ROOT / "text_encoder"
    names = {name for name in PINS if name.startswith("text_encoder/")}
    for name in sorted(names):
        path = ROOT / name
        require(path.is_file() and path.stat().st_size == PINS[name][0], name)
        if deep:
            verify(path, name)
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = {Path(n).name for n in names if n.endswith(".safetensors")}
    require(len(shards) == 11 and set(index.values()) == shards, "unexpected encoder shards")


def audit(deep=True):
    if deep:
        verify(CONFIG, "base/config.json")
        verify(ROOT / "base/model.safetensors.index.json", "base/model.safetensors.index.json")
        for src, dst, _ in media():
            verify(src, dst.relative_to(MODEL).as_posix())
        if (ROOT / "turbo_vae").is_dir():
            for key in ("turbo_vae/model.safetensors", "turbo_vae/config.json"):
                verify(ROOT / key, key)
        verify_encoder()
    index = json.loads((ROOT / "base/model.safetensors.index.json").read_bytes())["weight_map"]
    names = {Path(shard(i)).name for i in range(1, 42)}
    require(len(index) == 856 and set(index.values()) == names, "incomplete DiT index")
    for i in range(1, 42):
        path = ROOT / shard(i)
        keys, _ = header(path)
        require(set(keys) == {k for k, v in index.items() if v == path.name}, path)
        if deep and i not in range(4, 40):
            verify(path, shard(i))
    for layer_id in LAYERS:
        seal(layer_id, deep)
    print("41 DiT headers, 36 packed layers.", "Verified source pins." if deep else "Headers only.")


def copy(src, dst, digest=None):
    """Resume a verified prefix. Never replace a conflicting completed file."""
    require(not dst.is_symlink(), dst)
    if src.resolve() == dst.resolve():
        require(src.is_file() and (not digest or sha(src) == digest), src)
        return
    expected = digest or sha(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        require(sha(dst) == expected, f"conflicting destination {dst}")
        return
    tmp = dst.with_name(dst.name + ".part")
    require(not tmp.is_symlink() and (not tmp.exists() or tmp.stat().st_nlink == 1), tmp)
    with src.open("rb") as reader:
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset:
            remaining = offset
            prefix = hashlib.sha256()
            while remaining:
                buf = reader.read(min(remaining, 4 << 20))
                if not buf:
                    break
                prefix.update(buf)
                remaining -= len(buf)
            if remaining or prefix.hexdigest() != sha(tmp):
                reader.seek(0)
                offset = 0
        with tmp.open("ab" if offset else "wb") as out:
            shutil.copyfileobj(reader, out, length=4 << 20)
            out.flush()
            os.fsync(out.fileno())
    require(sha(tmp) == expected, tmp)
    durable_move(tmp, dst)


def plan(rank, *, deep=True):
    """Rank-relative runtime files. Keep audit sidecars out of the inference inventory."""
    require(rank in range(4), rank)
    for i in LAYERS:
        manifest = seal(i, deep=deep)
        for name in (expert(rank), DENSE, SPLIT):
            rel = Path(layer(i)) / name
            yield ROOT / rel, rel, manifest["files"].get(name, {}).get("sha256")
    for name in [shard(i) for i in (1, 2, 3, 40, 41)] + ["base/model.safetensors.index.json"]:
        yield ROOT / name, Path(name), PINS[name][1]
    yield CONFIG, Path("base/config.json"), PINS["base/config.json"][1]


def media(rank=0):
    """Yield media codec files required on this rank.

    Wan2.2_VAE.pth is staged on all 4 ranks for SP-4 strip decoding; EAR-VAE,
    audio statistics, and optional TurboVAED stay rank-0-only.
    """
    yield ROOT / "vae/Wan2.2_VAE.pth", MODEL / "vae/Wan2.2_VAE.pth", PINS["vae/Wan2.2_VAE.pth"][1]
    if rank != 0:
        return
    for name in (
        "base/audio_latent_stats.safetensors",
        "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ):
        yield ROOT / name, MODEL / name, PINS[name][1]


def sidecars(rank):
    """Stage the original per-layer audits and optional rank-zero preview assets."""
    for i in LAYERS:
        rel = Path(layer(i)) / "manifest.json"
        yield ROOT / rel, MODEL / f"ep4_ready/rank{rank}" / rel, None
    if rank == 0 and (ROOT / "turbo_vae").is_dir():
        for name in ("turbo_vae/config.json", "turbo_vae/model.safetensors"):
            yield ROOT / name, MODEL / name, PINS[name][1]


def stage(rank, dry_run):
    dest = MODEL / f"ep4_ready/rank{rank}"
    encoder = ROOT / "text_encoder"
    tp = dest / "text_encoder_tp4"
    jobs = [(src, dest / rel, digest) for src, rel, digest in plan(rank, deep=not dry_run)]
    jobs.extend(media(rank))
    jobs.extend(sidecars(rank))
    verify_encoder(deep=not dry_run)
    for src in sorted(encoder.iterdir()):
        if (
            src.is_file()
            and src.suffix in {".txt", ".json", ".model", ".jinja"}
            and not src.name.endswith(".index.json")
        ):
            jobs.append((src, tp / src.name, PINS["text_encoder/" + src.name][1]))
    require((encoder / "config.json").is_file(), encoder)
    require((encoder / "model.safetensors.index.json").is_file(), encoder)
    needed = QSIZE + sum(src.stat().st_size for src, dst, _ in jobs if not dst.exists())
    print(json.dumps(dict(rank=rank, files=len(jobs) + 1, space_budget_bytes=needed)))
    if dry_run:
        return
    MODEL.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(MODEL).free > needed + 2**32, "insufficient staging space")
    for src, dst, digest in jobs:
        copy(src, dst, digest)
    from magi2_gb10.runtime.qwen_pack import pack

    with tempfile.TemporaryDirectory(dir=tp) as scratch:
        packed = Path(scratch) / "model.safetensors"
        pack(encoder, packed.parent, rank)
        require(packed.stat().st_size == QSIZE, packed)
        final = tp / packed.name
        if final.exists():
            require(sha(final) == sha(packed), final)
        else:
            durable_move(packed, final)
    print("ready", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "extract-bf16-split", "stage"])
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--headers-only", action="store_true")
    args = parser.parse_args()
    if args.dry_run and args.action != "stage":
        parser.error("--dry-run applies only to stage")
    if args.action == "audit":
        audit(not args.headers_only)
    elif args.action == "extract-bf16-split":
        for i in LAYERS:
            print(json.dumps(extract(i)), flush=True)
    elif args.rank is None:
        parser.error("stage requires --rank")
    else:
        stage(args.rank, args.dry_run)


if __name__ == "__main__":
    main()
