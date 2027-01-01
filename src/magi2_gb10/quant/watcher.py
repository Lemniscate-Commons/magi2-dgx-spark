"""Quantize completed local MAGI-2 shards without starting a download."""

import argparse
import pathlib
import time

from magi2_gb10.paths import SOURCE
from magi2_gb10.quant.manifest import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", type=pathlib.Path, default=SOURCE)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--once", action="store_true", help="one pass over complete local shards")
    ap.add_argument("--watch", action="store_true", help="wait for atomically published shards")
    args = ap.parse_args()
    from magi2_gb10.quant.packing import quantize_moe_shard, self_test, torch

    torch.set_num_threads(args.threads)
    if args.self_test:
        self_test()
        return
    root = args.root
    if not (root / "base").is_dir():
        ap.error("missing base directory")
    from magi2_gb10.quant.stage import seal

    verified = set()
    while not (root / "STOP_QUANT").exists():
        missing = []
        for idx in range(4, 40):
            name = f"base/model-{idx:05d}-of-00041.safetensors"
            path = root / name
            output = root / f"quant_46/layer_{idx - 2:02d}"
            if (output / "manifest.json").exists():
                if idx not in verified:
                    seal(idx - 2, deep=True, source=path, packed=output)
                    verified.add(idx)
                continue
            if not path.is_file() or path.with_suffix(".safetensors.part").exists():
                missing.append(name)
                continue
            verify(path, name)
            result = quantize_moe_shard(path, root / "quant_46")
            verified.add(idx)
            print(name, result["min_nvfp4_cos"], result["min_mxfp8_cos"], flush=True)
        if not missing:
            return
        if args.once or not args.watch:
            raise SystemExit(f"Missing {len(missing)} shards, starting with {missing[0]}")
        time.sleep(15)


if __name__ == "__main__":
    main()
