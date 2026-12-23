"""Check that the demo runs offline and verification catches changed outputs."""
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from when_judges_agree.__main__ import demo
from when_judges_agree.verify import verify


class CLITests(unittest.TestCase):
    def test_demo_is_offline(self):
        stdout = io.StringIO()
        with patch("when_judges_agree.inputs.urlopen") as network, redirect_stdout(stdout):
            demo()
        network.assert_not_called()
        self.assertIn("Coverage 50.0%, gross coverage 40.0%", stdout.getvalue())
        self.assertIn("unresolved panel", stdout.getvalue())

    def test_empty_offline_cache_reports_next_step(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-m", "when_judges_agree", "reproduce",
                 "--work", folder, "--offline"], text=True, capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fetch", result.stderr)

    def test_verification_rejects_drift(self):
        with tempfile.TemporaryDirectory() as folder, patch("when_judges_agree.verify.recount"):
            import json
            from when_judges_agree import verify as module
            path = Path(module.__file__).with_name("expected.json")
            for name in json.loads(path.read_text(encoding="utf-8")):
                file = Path(folder) / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("altered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV mismatch"):
                verify(Path(folder))
