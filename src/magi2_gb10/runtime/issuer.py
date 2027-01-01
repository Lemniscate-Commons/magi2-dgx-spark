"""Issue an exclusive, write-once receipt from an already completed generation."""
import argparse
import hashlib
import json
from pathlib import Path


def issue(root, commit, pin, name="receipt.json"):
    from magi2_gb10.runtime.receipt import evidence

    root = Path(root).resolve(strict=True)
    if Path(name).name != name:
        raise ValueError("Receipt must be inside run root")
    obj = evidence(root, commit, pin)
    data = json.dumps(obj, indent=2, allow_nan=False).encode()
    with (root / name).open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--weight-sha256", required=True)
    args = cli.parse_args(argv)
    print(issue(args.root, args.commit, args.weight_sha256))


if __name__ == "__main__":
    main()
