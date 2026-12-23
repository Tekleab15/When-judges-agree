"""Synthetic parser tests. No benchmark downloads or Arrow dependency required."""

import unittest

from when_judges_agree.prepare import align_text, check_jev, decode_order, score_vote
from when_judges_agree.templates import render


class TextTests(unittest.TestCase):
    def test_templates(self):
        self.assertEqual(
            render("tulu", "q", "a"),
            "<|user|>\nq\n<|assistant|>\na<|end_of_text|>",
        )
        prefix = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(
            render("internlm", "q", "a"),
            f"<s>{prefix}a<|im_end|>\n<|reward|>",
        )
        self.assertEqual(
            render("skywork_qwen", "q", "\n<think>\nt\n</think>\n\na"),
            f"{prefix}<think>\nt\n</think>\n\na<|im_end|>\n",
        )
        with self.assertRaises(ValueError):
            render("unknown", "q", "a")

    def test_score_ties_and_invalid_scores(self):
        self.assertEqual(score_vote([[2.1], [4.0], [3.5]]), 1)
        for scores in ([], [1, 1], [float("nan"), 3], [4, float("inf")]):
            self.assertEqual(score_vote(scores), -1)
        with self.assertRaises(ValueError):
            score_vote([[1, 2]])

    def test_content_alignment_even_when_ids_are_wrong(self):
        refs = [
            dict(id=idx, prompt=q, chosen=["yes"], rejected=["no"], subset="X", num_correct=1)
            for idx, q in enumerate(["q1", "q2"])
        ]
        trace = dict(
            id=[0, 1],
            text=[[render("tulu", q, a) for a in ("yes", "no")] for q in ("q2", "q1")],
            scores=[[1, 2], [3, 2]],
            subset=["X", "X"],
            num_correct=[1, 1],
        )
        self.assertEqual(align_text("tulu", refs, trace), {0: 0, 1: 1})
        with self.assertRaises(ValueError):
            align_text("tulu", [refs[0], refs[0]], trace)
        trace["text"][1].reverse()
        with self.assertRaises(ValueError):
            align_text("tulu", refs, trace)


class VisionTests(unittest.TestCase):
    def test_repeated_display_swaps(self):
        row = dict(response=["alpha", "beta"], ranking=[0, 1])
        for swap, number, status, expected in [
            (0, 1, "agree", "A"),
            (1, 2, "agree", "A"),
            (1, 1, "reject", "B"),
            (0, -1, "doesntMatch", "x"),
        ]:
            with self.subTest(swap=swap, number=number):
                a, b = row["response"][swap], row["response"][1 - swap]
                row["meta"] = dict(
                    filter_prompt=f"Answer 1: {a}\n\nAnswer 2: {b}",
                    random_number=swap,
                    filter_number=number,
                    flag_status=status,
                )
                self.assertEqual(decode_order(row), ("BA" if swap else "AB", number, expected))

    def test_archive_inconsistencies(self):
        meta = dict(
            filter_prompt="Answer 1: a\n\nAnswer 2: b",
            random_number=0, filter_number=1, flag_status="agree",
        )
        for change in (
            {"filter_prompt": "missing responses"},
            {"random_number": 1},
            {"filter_number": 0},
            {"flag_status": "reject"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decode_order(dict(response=["a", "b"], ranking=[0, 1], meta=meta | change))

    def test_jev_checks_sequence_and_label_orientation(self):
        refs = [dict(id="repeat", human_ranking=order) for order in ([0, 1], [1, 0])]
        scores = [
            dict(id="repeat", first_is_better=flag, p_first_better=0.5)
            for flag in (True, False)
        ]
        check_jev(refs, scores)
        for altered in (scores[::-1], scores[:1], [scores[0], scores[1] | {"p_first_better": 2}]):
            with self.assertRaises(ValueError):
                check_jev(refs, altered)
