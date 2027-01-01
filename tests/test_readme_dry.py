"""Snapshot every shell command and exercise each generation example on CPU."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def commands(path):
    lines = []
    for code in re.findall(r"`{3}bash\n(.*?)`{3}", path.read_text("utf-8"), re.S):
        for line in code.replace("\\" + "\n", " ").splitlines():
            parts = shlex.split(line, comments=True)
            if not parts or parts in (["("], [")"]):
                continue
            lines.append(parts)
    return lines


class Examples(unittest.TestCase):
    def test_commands(self):
        en, zh = (commands(ROOT / name) for name in ("README.md", "README_zh.md"))
        self.assertEqual(en, zh)
        expected = json.loads((ROOT / "configs/public/readme_commands.json").read_bytes())
        self.assertEqual(en, expected)
        checked = []
        for cmd in en:
            for arg in cmd:
                if arg.startswith("scripts/"):
                    self.assertTrue((ROOT / arg).is_file(), arg)
            if cmd[:2] != ["bash", "scripts/run_unified.sh"]:
                continue
            opts = cmd[2:]
            self.assertIn("--loudnorm", opts)
            opts[opts.index("--run-id")] = "--run-dir"
            if "--dry-run" not in opts:
                opts.append("--dry-run")
            result = subprocess.check_output([sys.executable, "-B", "-m",
                "magi2_gb10.runtime.unified_resident", *opts], cwd=ROOT)
            job = json.loads(result)
            checked.append((Path(job.get("run_dir", "pair")).name, job.get("resolution"),
                            job.get("steps"), job.get("fps")))
        self.assertEqual(checked, [
            ("tokyo5", "540p", 16, 12.5),
            ("demo720", "720p", 16, 12.5), ("demo720", "720p", 16, 12.5),
            ("demo720_draft", "720p", 10, 12.5), ("demo720_v12", "720p", 16, 12.5),
            ("demo540", "540p", 10, 12.5), ("pair", None, None, None), ("pair", None, None, None)])

    def test_public_inputs(self):
        def cfg(name):
            return json.loads((ROOT / "configs" / name).read_bytes())
        data = cfg("public/tokyo_rain_540p5.json")
        self.assertEqual((data["seconds"], data["seed"], data["fps"]), (5, 121, 12.5))
        self.assertEqual(hashlib.sha256(data["prompt"].encode()).hexdigest(), "31144fc59867ab50e268e8f7c24669973c7a5334cd8a441dab9b7820ffc32f6e")
        self.assertEqual(len(cfg("six_groups.example.json")["reference_groups"]), 6)
        for res in ("540p", "720p"):
            self.assertEqual(cfg(f"sample_{res}_i2av.example.json")["fps"], 12.5)
