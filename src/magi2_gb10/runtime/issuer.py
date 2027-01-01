"""Issue an exclusive, write-once receipt from an already completed generation."""
import hashlib
import json
from pathlib import Path

from magi2_gb10.runtime.receipt import evidence, parser


def issue(root, commit, pin, name="receipt.json"):
    root = Path(root).resolve(strict=True)
    if Path(name).name != name:
        raise ValueError("Receipt must be inside run root")
    obj = evidence(root, commit, pin)
    data = json.dumps(obj, indent=2, allow_nan=False).encode()
    with (root / name).open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    args = parser().parse_args()
    print(issue(args.root, args.commit, args.weight_sha256))
