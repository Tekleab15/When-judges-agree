"""Small, synthetic vote examples with no network or model dependencies."""

import unittest

import numpy as np

from when_judges_agree import consensus as c


def make_vote(votes, gold="A", group="image"):
    row = {
        "category": "General", "image_group": group, "reference": gold,
        "test_row": "0", "source": "synthetic",
    }
    return c.decision(row, votes)


class VoteTests(unittest.TestCase):
    def test_invalid_repetitions_do_not_vote(self):
        self.assertEqual(c.vote("xxABxB"), "B")
        for choices in ("x", "ABxx", ""):
            self.assertEqual(c.vote(choices), "-")

    def test_jev_boundary(self):
        self.assertEqual(c.jev_vote("0.5"), "-")
        self.assertEqual(c.jev_vote("0.49999999999999999"), "B")
        self.assertEqual(c.jev_vote("0.50000000000000001"), "A")
        for invalid in ("-1", "NaN", "1.001"):
            with self.assertRaises(ValueError):
                c.jev_vote(invalid)

    def test_order_balancing_weights_orders_equally(self):
        self.assertEqual(c.vote("AAAxB"), "A")
        self.assertEqual(c.balanced("AAA", "xB"), "-")
        self.assertEqual(c.balanced("AA", "xx"), "-")
        self.assertEqual(c.balanced("BA", "Ax"), "A")

    def test_tied_or_incomplete_panels_defer(self):
        tie = make_vote("AABB")
        self.assertTrue(tie["complete"])
        self.assertEqual(tie["k"], 0)
        missing = make_vote("AA-")
        self.assertFalse(missing["complete"])
        self.assertEqual(missing["win"], "-")
        self.assertEqual(missing["k"], 0)

    def test_displayed_position_checked_before_aggregation(self):
        row = {
            "test_row": "1", "item_hash": "id", "image_group": "image",
            "category": "General", "source": "synthetic", "reference": "B",
            "GPT4o": "B", "Claude35": "A", "QwenMax": "", "InternVL": "",
            "Llama": "", "p_first": "0.1", "order_agree": "1", "repeated_id": "0",
        }
        runs = [
            dict(test_row="1", judge="GPT4o", order="BA", number="1", choice="B"),
            dict(test_row="1", judge="Claude35", order="AB", number="1", choice="A"),
        ]
        records, scenarios = c.reconstruct([row], runs)
        self.assertEqual(records[0]["votes"], "BAB")
        self.assertEqual(records[0]["dissenter"], "Claude35")
        self.assertEqual(records[0]["error"], 0)
        self.assertEqual(scenarios["balanced_order"][0]["k"], 0)
        runs[0]["choice"] = "A"
        with self.assertRaisesRegex(ValueError, "swap mismatch"):
            c.reconstruct([row], runs)


class ContributionTests(unittest.TestCase):
    def test_pair_filtering_gain_has_both_signs(self):
        # One image cluster with two unanimous cases and three split votes.
        # The agreeing pair errs on two splits. Majority risk is 3/5.
        rows = [
            make_vote("AAA"), make_vote("BBB"),
            make_vote("BAA", "B"), make_vote("ABA"), make_vote("AAB", "B"),
        ]
        counts = c._cluster_counts(rows)
        self.assertEqual(counts.shape, (1, 4, 2))
        self.assertEqual(counts[0].tolist(), [[2, 1], [3, 2], [3, 1], [3, 2]])
        effects, _ = c._effects("General", rows, np.random.default_rng(0))
        np.testing.assert_allclose(
            [r["change"] for r in effects], [1 / 6, -1 / 6, 1 / 6]
        )
        # Only the components with the common denominator sum to 3/5 - 1/2.
        self.assertAlmostEqual(sum(r["gain_component"] for r in effects), 0.1)
        self.assertEqual(effects[1]["removed_matches"], 1)
        self.assertEqual(effects[1]["removed_errors"], 0)

    def test_native_pair_allows_unavailable_third_vote(self):
        rows = [make_vote("AA-"), make_vote("BBA"), make_vote("A-B")]
        pair = c.native_pairs(rows)[0]
        self.assertEqual(pair["pair"], "GPT4o+Claude35")
        self.assertEqual(pair["both_votes"], 2)
        self.assertEqual(pair["accepted"], 2)
        self.assertEqual(pair["errors"], 1)
        self.assertEqual(pair["gross"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
