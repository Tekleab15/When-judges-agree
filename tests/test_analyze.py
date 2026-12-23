"""Small transfer experiments with explicit, hand-checkable outcomes."""

import math
import unittest

import numpy as np

from when_judges_agree import analyze as a


def example(group, votes="000", gold=0, task="train"):
    return a.decision(dict(item=group + str(votes), category=task, group=group, gold=gold,
                           v1=votes[0], v2=votes[1], v3=votes[2]))


class TransferTests(unittest.TestCase):
    def test_coverage_counts_missing_and_split_cases_differently(self):
        rows = [example("a"), example("b", "110"), example("c", "012"),
                example("d", [0, 0, -1])]
        q = a.summary(rows, 3)
        self.assertEqual((q["complete"], q["decidable"], q["accepted"]), (3, 2, 1))
        self.assertEqual((q["coverage"], q["gross"]), (0.5, 0.25))
        self.assertEqual((q["base"], q["risk"], q["gain"]), (0.5, 0, 0.5))

    def test_half_is_inclusive_and_independent_of_reference(self):
        rows = [example("0"), example("1", "001"), example("2", "012")]
        self.assertEqual(a.gate(rows, 0.5), 3)
        self.assertEqual(a.gate(rows, 0.501), 2)
        self.assertEqual(a.gate([{"m": r["m"], "k": r["k"]} for r in rows], 0.5), 3)
        with self.assertRaises(ValueError):
            a.gate([example("0", "012")], 0.5)

    def test_purge_target_groups_and_reverse_source_halves(self):
        rows = [example("0"), example("0", "111"), example("f"),
                example("3"), example("3", task="held")]
        cal, src, target = a.split(rows, "held")
        self.assertEqual([len(x) for x in (cal, src, target)], [2, 1, 1])
        self.assertEqual({r["group"] for r in cal}, {"0"})
        self.assertEqual(a.split(rows, "held", True), (src, cal, target))

    def test_transfer_change_decomposes(self):
        rows = [example("0"), example("8"), example("9", "110"),
                example("2", "000", 1, "held"), example("c", "001", 0, "held")]
        fold = next(a.folds("RB", rows, 0.5, "main", False))
        self.assertEqual(fold["target"], "held")
        self.assertEqual((fold["delta_base"], fold["delta_gain"], fold["delta_risk"]),
                         (0.0, -1.0, 1.0))

    def test_risk_undefined_when_nothing_is_accepted(self):
        self.assertTrue(math.isnan(a.summary([example("a", "001")], 3)["risk"]))

    def test_bootstrap_keeps_whole_image_group(self):
        # Two items in one image group always travel together.
        rows = [example("a"), example("a", "111")]
        samples = a.bootstrap(rows, 3, np.random.default_rng(7))
        np.testing.assert_array_equal(samples["risk"], np.full(a.DRAWS, 0.5))
        np.testing.assert_array_equal(samples["gain"], np.zeros(a.DRAWS))
