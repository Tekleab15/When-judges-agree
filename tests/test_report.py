"""Exercise the numerical display conventions without downloading data."""

import tempfile
import unittest
from pathlib import Path

from when_judges_agree.report import JUDGES, TASKS, _errors, _interval, _read, _split_rows


class ReportTests(unittest.TestCase):
    def test_duplicate_keys_fail_instead_of_replacing_an_estimate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.csv"
            path.write_text("task,judge,value\nA,X,1\nA,X,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate key"):
                _read(path.parent, "metrics", "task", "judge")

    def test_error_and_percentage_point_units(self):
        row = {"errors": "2", "accepted": "8", "risk": "0.25",
               "change": "-0.02", "sim_lo": "-0.05", "sim_hi": "0.01"}
        self.assertEqual(_errors(row), "2/8 (25.0%)")
        self.assertEqual(_interval(row, "change", "sim"), "−2.0 [−5.0, +1.0]")

    def test_dissent_totals_count_cases_before_division(self):
        contrasts = {}
        for i, judge in enumerate(JUDGES):
            for j, task in enumerate(TASKS):
                contrasts[task, judge] = {"removed_errors": str(i), "removed": str(i + j + 1)}
        self.assertEqual(list(_split_rows(contrasts))[-1], ["All splits", "3/6", "3/9", "3/12"])
