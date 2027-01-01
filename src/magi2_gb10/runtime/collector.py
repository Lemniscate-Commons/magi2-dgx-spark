# SPDX-License-Identifier: Apache-2.0
"""Record exits, generate a weight inventory and collect byte-exact public evidence.

Only --issue loads the ML/media stack. All other commands use the standard library.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from magi2_gb10.runtime.provenance import expected_files, identity


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _id(name):
    _require(isinstance(name, str) and re.fullmatch("[a-zA-Z0-9_-]+", name), "Invalid run ID")
    return name


def _valid_hash(text, length=64):
    return isinstance(text, str) and re.fullmatch(f"[a-f0-9]{{{length}}}", text)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(root, name):
    path = root / name
    _require(not path.is_symlink() and path.is_file(), f"Invalid evidence path: {name}")
    return path.read_bytes()


def _dump(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def _publish(path, binary):
    if path.is_symlink():
        raise ValueError("Symlink in evidence destination")
    if path.exists():
        _require(path.read_bytes() == binary, "Conflicting evidence: " + path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            stream.write(binary)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _revision(repo):
    expanded = (repo / "scripts" / "revision.txt").read_text("ascii").strip()
    if _valid_hash(expanded, 40):
        return expanded  # git archive export-subst

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    _require(not git("status", "--porcelain", "--untracked-files=all", "--", "src", "scripts",
                     "pyproject.toml", ".gitattributes"), "Use a clean source checkout or git archive")
    revision = git("rev-parse", "HEAD")
    _require(_valid_hash(revision, 40), "Missing source revision")
    return revision


def inventory(root, rank):
    """Hash each required runtime file directly from the completed rank tree."""
    result = {}
    root = root.resolve(strict=True)
    for name in sorted(expected_files(root, rank)):
        p = (root / name).resolve(strict=True)
        _require(p.is_relative_to(root) and p.is_file(), "Inventory path outside model directory")
        with p.open("rb") as f:
            before = identity(os.fstat(f.fileno()))
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
            with p.open("rb") as check:
                _require(before == identity(os.fstat(f.fileno())) == identity(os.fstat(check.fileno())),
                         "Weight changed")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return dict(rank=rank, files=result)


def merge_inventory(paths):
    ranks = {}
    for path in paths:
        data = json.loads(path.read_bytes())
        rank = data.get("rank")
        _require(type(rank) is int and rank in range(4) and str(rank) not in ranks, "Rank coverage")
        files = data["files"]
        _require(isinstance(files, dict) and set(files) == expected_files(None, rank)
                 and all(_valid_hash(h) for h in files.values()), "Inventory coverage")
        ranks[str(rank)] = files
    _require(len(ranks) == 4, "Missing rank")
    return {"schema": 1, "ranks": ranks}


def record(root, rank, commit, pin, exit_code, batch):
    """Written by the launcher after the local child process returns."""
    _require(_valid_hash(commit, 40) and rank in range(4), "Unknown source or rank")
    session = _id(root.name)
    jobs = {}
    if exit_code == 0:
        for folder in (root.iterdir() if batch else (root,)):
            if not folder.is_dir() or folder.is_symlink():
                continue
            result = f"result-rank{rank}.json"
            if not (folder/result).exists():  # cancellation never becomes an issued shot
                continue
            files = {n: _sha(_read(folder, n)) for n in (result, f"steps-rank{rank}.json")}
            jobs[_id(folder.name)] = files
    entry = dict(session=session, batch=batch, rank=rank, commit=commit, weight_manifest_sha256=pin,
                 exit_code=exit_code, jobs=jobs)
    _publish(root/f"launch-rank{rank}.json", _dump(entry))


def launch(argv):
    from magi2_gb10.runtime.unified_resident import parse_args

    repo = Path(os.environ["MAGI2_REPO"]).resolve(strict=True)
    rank = int(os.environ["MAGI2_RANK"])
    args = parse_args(argv)
    root = Path(args.run_dir).resolve()
    _id(root.name)
    _require(root.parent == Path(os.environ["MAGI2_RUN_DIR"]).resolve()
             and not root.exists(), "Refusing non-fresh launch path")
    commit = _revision(repo)
    code = subprocess.run(["bash", str(repo/"scripts/run_node.sh"), str(rank), "unified", *argv]).returncode
    if root.is_dir():
        record(root, rank, commit, args.weight_sha256, code, bool(args.jobs))
    return code


def collect(roots, job, commit, pin):
    """Read four independent rank roots in rank order. Publish launch.json last."""
    _require(_valid_hash(commit, 40) and _valid_hash(pin), "Pin commit and weight inventory")
    sources = [Path(p).resolve(strict=True) for p in roots]
    _require(len(sources) == len(set(sources)) == 4, "Supply four distinct rank directories in rank order")
    if job is not None:
        _id(job)
    payload = {}
    exits = []
    records = []
    session = None
    for rank, source in enumerate(sources):
        meta = _read(source, f"launch-rank{rank}.json")
        entry = json.loads(meta)
        if rank == 0:
            session = _id(entry["session"])
        run_id = job if job is not None else session
        _require(entry.get("session") == session and entry.get("batch") is (job is not None)
                 and type(entry.get("rank")) is int and entry["rank"] == rank
                 and entry.get("commit") == commit and entry.get("weight_manifest_sha256") == pin
                 and type(entry.get("exit_code")) is int and entry["exit_code"] == 0, "Invalid launcher scope")
        folder = source/job if job else source
        _require(folder.is_dir() and not folder.is_symlink(), "Missing job directory")
        result = f"result-rank{rank}.json"
        file_map = entry["jobs"].get(run_id)
        _require(isinstance(file_map, dict) and set(file_map) == {result, f"steps-rank{rank}.json"},
                 "Unknown, cancelled or incomplete job")
        for name, expected in file_map.items():
            raw = _read(folder, name)
            _require(_sha(raw) == expected, f"Modified worker file: {name}")
            payload[name] = raw
        row = json.loads(payload[result])
        _require(row.get("rank") == rank and row.get("name") == run_id
                 and row.get("weight_manifest_sha256") == pin, "Wrong job, rank or inventory")
        exits.append(entry["exit_code"])
        records.append(_sha(meta))
        payload[f"launch-rank{rank}.json"] = meta
    dest = sources[0]/job if job else sources[0]
    for name, binary in payload.items():
        _publish(dest/name, binary)
    launch_data = dict(run_id=run_id, session=session, batch=job is not None, commit=commit,
                       weight_manifest_sha256=pin, exit_codes=exits, launcher_sha256=records)
    _publish(dest/"launch.json", _dump(launch_data))
    return dest


def main(argv=None):
    import sys

    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["launch"]:
        return launch(args[1:])
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="cmd", required=True)
    scan = sub.add_parser("inventory")
    scan.add_argument("--root", type=Path, required=True)
    scan.add_argument("--rank", type=int, required=True, choices=range(4))
    merge = sub.add_parser("merge-inventory")
    merge.add_argument("--parts", nargs=4, type=Path, required=True)
    for cmd in (scan, merge):
        cmd.add_argument("--out", type=Path, required=True)
    submit = sub.add_parser("collect")
    submit.add_argument("--ranks", nargs=4, type=Path, required=True)
    submit.add_argument("--job", help="Required only for a --jobs session")
    submit.add_argument("--commit", required=True)
    submit.add_argument("--weight-sha256", required=True)
    submit.add_argument("--issue", action="store_true", help="Also issue and verify L0-L5 with media extras")
    ns = cli.parse_args(args)
    if ns.cmd == "collect":
        folder = collect(ns.ranks, ns.job, ns.commit, ns.weight_sha256)
        result = {"launch_sha256": _sha(_read(folder, "launch.json"))}
        if ns.issue:
            from magi2_gb10.runtime.issuer import issue
            from magi2_gb10.runtime.receipt import verify

            signature = issue(folder, ns.commit, ns.weight_sha256)
            verify(folder, "receipt.json", signature, ns.commit, ns.weight_sha256)
            result["receipt_sha256"] = signature
        print(json.dumps(result))
    else:
        data = inventory(ns.root, ns.rank) if ns.cmd == "inventory" else merge_inventory(ns.parts)
        binary = _dump(data)
        _publish(ns.out, binary)
        print(_sha(binary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
