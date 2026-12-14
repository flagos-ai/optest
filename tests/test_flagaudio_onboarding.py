# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from pathlib import Path

import yaml

from flagos_optest import run_tests

ROOT = Path(__file__).resolve().parents[1]


class FlagAudioOnboardingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repos = yaml.safe_load(
            (ROOT / ".github/configs/repos.yaml").read_text(encoding="utf-8")
        )

    def test_only_h800_is_enabled(self):
        config = self.repos["repos"]["FlagAudio"]
        self.assertEqual(config["default_branch"], "main")
        enabled = {n for n, b in config["backends"].items() if b["enabled"]}
        self.assertEqual(enabled, {"H800"})
        self.assertNotIn("container_images", config)

    def test_central_flag_gems_wheel_is_kept(self):
        config = self.repos["repos"]["FlagAudio"]
        self.assertNotIn("deps", config)
        self.assertIn("flag-gems", self.repos["defaults"]["deps"])

    def test_probe_precedes_flag_gems(self):
        libs = [name for name, _ in run_tests._KNOWN_LIBS]
        self.assertIn(("flag_audio", "FlagAudio"), run_tests._KNOWN_LIBS)
        self.assertLess(libs.index("flag_audio"), libs.index("flag_gems"))

    def test_workflow_dispatch_offers_repository(self):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/ops-test.yaml").read_text(encoding="utf-8")
        )
        trigger = workflow.get("on", workflow.get(True))
        options = trigger["workflow_dispatch"]["inputs"]["repo"]["options"]
        self.assertIn("FlagAudio", options)


if __name__ == "__main__":
    unittest.main()
