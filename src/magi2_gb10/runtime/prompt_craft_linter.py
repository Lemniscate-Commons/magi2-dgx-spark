# SPDX-License-Identifier: Apache-2.0
"""Advisory English/Chinese checks for time-coded briefs. Never rewrites prompts."""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import warnings


SPAN = re.compile(
    r"^[\[【][ \t]*(\d+(?:\.\d+)?)[ \t]*[s秒]?[ \t]*[-–—~至][ \t]*"
    r"(\d+(?:\.\d+)?)[ \t]*[s秒]?[ \t]*[\]】][ \t]*([^\r\n]*)\r?$",
    re.M | re.I,
)
WORDS = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]|[A-Za-z0-9]+(?:['.-][A-Za-z0-9]+)*")


def local_tokenizer(directory=None):
    root = os.getenv("MAGI2_MODEL_DIR")
    if not directory and root:
        directory = Path(root) / "ep4_ready/rank0/text_encoder_tp4"
    if not directory or not Path(directory).is_dir():
        return None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        warnings.warn(f"Local tokenizer unavailable ({type(exc).__name__}). Using character counts.")
        return None
    return lambda text: tokenizer.encode(text, add_special_tokens=False)


def units(text, tokenize=None):
    return len(tokenize(text)) if tokenize else len(WORDS.findall(text))


def lint(job, tokenize=None):
    if not isinstance(job, dict):
        raise ValueError("Expected a request object")
    if "id" in job and (not isinstance(job["id"], str) or not re.fullmatch("[a-zA-Z0-9_-]+", job["id"])):
        raise ValueError("Expected a path-safe request id")
    prompt = job.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("Expected UTF-8 text")
    issues = []
    seed = job.get("seed", 121)
    if type(seed) is not int or not 0 <= seed < 2**63:
        issues.append("seed")
    if job.get("enhance_prompt", False) is not False:
        issues.append("verbatim")
    n = units(prompt, tokenize)
    if not 12 <= n <= 2048:
        issues.append("length")
    groups = job.get("reference_groups", [])
    for num in re.findall(r"(?<![a-z])(?:ref|figure|image|audio|video)_?(\d+)(?!\d)", prompt, re.I):
        if not 1 <= int(num) <= len(groups):
            issues.append("unbound_reference")
            break
    beats = SPAN.findall(prompt)
    if not beats:
        issues.append("missing_timeline")
    cursor = Decimal(0)
    for lo, hi, action in beats:
        if Decimal(lo) != cursor or Decimal(hi) <= Decimal(lo):
            issues.append("gap_or_overlap")
        if units(action, tokenize) < 4:
            issues.append("action_too_short")
        cursor = Decimal(hi)
    if cursor != Decimal(str(job.get("seconds", 5.0))):
        issues.append("duration")
    if len(re.findall(r"^(?:Audio|Sound|声音|音效|音频|声场)\s*[:：]", prompt, re.M | re.I)) != 1:
        issues.append("audio_direction")
    if not re.search("镜头|镜位|机位|运镜|推近|跟拍|相机|三脚架|lens|camera|dolly|tripod", prompt, re.I):
        issues.append("camera")
    return dict(id=job.get("id"), seed=seed, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                units=n, method="local_tokenizer" if tokenize else "cjk_chars_and_words", beats=len(beats),
                seconds=float(cursor), issues=issues, passed=not issues)


def check(jobs, tokenize=None):
    reports = [lint(row, tokenize) for row in jobs]
    ids = [r["id"].casefold() for r in reports if r["id"] is not None]
    fingerprints = {(r["prompt_sha256"], r["seed"]) for r in reports}
    if not reports or len(ids) != len(set(ids)) or len(fingerprints) != len(reports):
        raise ValueError("Empty batch, duplicate id or repeated prompt and seed")
    if not all(row["passed"] for row in reports):
        raise ValueError(reports)
    return reports


def requests(path):
    """Resolve queue config paths relative to the queue, matching job_spec.queue."""
    raw = json.loads(path.read_bytes())
    queue = isinstance(raw, list) or (isinstance(raw, dict) and "jobs" in raw)
    rows = raw["jobs"] if queue and isinstance(raw, dict) else raw if queue else [raw]
    if not isinstance(rows, list):
        raise ValueError("Expected a jobs list")
    jobs = []
    for i, item in enumerate(rows):
        if isinstance(item, str):
            item = {"config": item}
        if not isinstance(item, dict):
            raise ValueError("Invalid job entry")
        name = item.get("id", f"job-{i:03d}")
        if "config" in item:
            if set(item) - {"config", "id"} or not isinstance(item["config"], str):
                raise ValueError("A config reference may only override the job id")
            item = json.loads((path.parent/item["config"]).read_bytes())
            if not isinstance(item, dict):
                raise ValueError("Expected request object")
        jobs.append(dict(item, id=name) if queue else item)
    return jobs


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", nargs="?", type=Path)
    cli.add_argument("--jobs", type=Path)
    cli.add_argument("--tokenizer-dir", type=Path)
    args = cli.parse_args(argv)
    if bool(args.input) == bool(args.jobs):
        cli.error("Provide a config or --jobs PATH")
    jobs = requests(args.jobs or args.input)
    print(json.dumps(check(jobs, local_tokenizer(args.tokenizer_dir)), indent=2))


if __name__ == "__main__":
    main()
