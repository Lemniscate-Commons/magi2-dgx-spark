"""Keep the dependency-free workflow in sync with every published CLI."""
from pathlib import Path
import re
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DevWorkflow(unittest.TestCase):
    def test_each_command_has_an_installed_help_check(self):
        project = tomllib.loads((ROOT/"pyproject.toml").read_text("utf-8"))["project"]
        actions = (ROOT/".github/workflows/ci.yml").read_text("utf-8")
        self.assertIn("v*-dev", actions)
        self.assertIn(" -B -S ", actions)
        self.assertEqual(set(project["scripts"]), set(re.findall(
            r"^ +([a-z0-9-]+) --help$", actions, re.M)))

    def test_documented_review_and_audio_policy(self):
        text = (ROOT/"docs/HARD_CUTS.md").read_text("utf-8")
        self.assertIn("--audio-policy keep_master", text)
        self.assertIn("magi2-reroll review", text)
        self.assertIn("magi2-collect collect", text)
        self.assertIn("run_id == job_id", text)
