"""Behavior of the offline raw-data command under missing, changed and valid inputs."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from when_judges_agree import audit_raw as cli


class RawCLITests(unittest.TestCase):
    def test_preflight_is_read_only_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            root = Path(tmp)
            broken = root / "results.json"
            broken.write_bytes(b"keep this")
            with patch("when_judges_agree.inputs.urlopen") as network:
                code = cli.main(["run", "--inputs", tmp, "--runs", str(root / "runs")])
                network.assert_not_called()
            self.assertEqual(code, 1)
            self.assertEqual(log.getvalue().count("MISSING"), 6)
            self.assertIn("MISMATCH", log.getvalue())
            self.assertEqual(broken.read_bytes(), b"keep this")
            self.assertFalse((root / "runs").exists())

    def test_check_is_never_a_claim_pass(self):
        with patch.object(cli, "preflight", return_value=True), patch.object(cli, "run") as run:
            with redirect_stdout(io.StringIO()) as log:
                self.assertEqual(cli.main(["check"]), 0)
            self.assertIn("No claims tested", log.getvalue())
            run.assert_not_called()

    def test_run_preserves_data_and_propagates_review_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "rb.csv").write_text("original")
            runs = root / "runs"
            with (patch.object(cli, "rebuild") as build,
                  patch.object(cli.checks, "audit") as audit,
                  patch.object(cli, "verify_tables") as tables,
                  patch.object(cli, "analyze_and_verify") as analysis):
                tables.return_value = {"rb.csv": {"matches": True}}
                audit.return_value = {"status": "REVIEW"}
                self.assertEqual(cli.run(root, runs), 2)
                analysis.assert_not_called()
                audit.return_value = {"status": "PASS"}
                self.assertEqual(cli.run(root, runs, True), 0)
                analysis.assert_called_once()
                tables.return_value = {"rb.csv": {"matches": False}}
                self.assertEqual(cli.run(root, runs, True), 1)
                analysis.assert_called_once()
                self.assertEqual(len({c.args[1] for c in build.call_args_list}), 3)
            self.assertEqual((data / "rb.csv").read_text(), "original")
            receipts = [json.loads(p.read_text()) for p in runs.glob("*/raw_claims.json")]
            self.assertCountEqual([r["status"] for r in receipts], ["REVIEW", "PASS", "FAIL"])
            self.assertTrue(all(r["analysis"] == "NOT_RUN" for r in receipts if r["status"] != "PASS"))
