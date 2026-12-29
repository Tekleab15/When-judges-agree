"""Synthetic parity and rejection tests for the raw claims audit."""
import csv
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from when_judges_agree import _raw_checks as audit


class RawCheck(unittest.TestCase):
    def test_ties_and_missing(self):
        self.assertEqual(audit.score_vote([[1.0], [1.0], [0.0]]), -1)
        self.assertEqual(audit.score_vote([1, float('nan')]), -1)
        self.assertEqual(audit.score_vote([1, 1.000001]), 1)
        self.assertEqual(audit.trio_decision({'Claude35': 'x', 'GPT4o': 'AB'}, Decimal('0.50')), ('---', '-'))
        self.assertEqual(audit.trio_decision({'Claude35': 'A', 'GPT4o': 'BB'}, Decimal('0.5000001')), ('BAA', 'A'))

    def test_reversed_order(self):
        row = example()
        self.assertEqual(audit.decode(row, 'synthetic'), ('BA', 2, 'A'))
        row['meta'].update(filter_number=-1, flag_status='doesntMatch')
        self.assertEqual(audit.decode(row, 'synthetic'), ('BA', -1, 'x'))
        row['meta']['flag_status'] = 'agree'
        with self.assertRaisesRegex(audit.AuditFailure, 'Agreement flag'):
            audit.decode(row, 'synthetic')
        row['meta']['random_number'] = 0
        with self.assertRaisesRegex(audit.AuditFailure, 'Prompt order'):
            audit.decode(row, 'synthetic')

    def test_bad_inputs_stop(self):
        with tempfile.TemporaryDirectory() as t:
            raw = Path(t)
            (raw / 'inference_results.zip').write_bytes(b'incorrect')
            obj = audit.audit(raw, raw)
            self.assertEqual(obj['status'], 'FAIL')
            self.assertIn('digest mismatch', obj['error'])
            self.assertTrue(all(x['status'] == 'NOT_RUN' for x in obj['checks']))

    def test_jev_repeated_ids(self):
        rows = [dict(id='same', human_ranking=r) for r in [[0, 1], [1, 0]]]
        scores = [dict(id='same', first_is_better=v, p_first_better=Decimal('.5')) for v in [True, False]]
        self.assertEqual(audit.jev_audit(rows, scores, {})['ordered_ids_and_orientations'], 2)
        with self.assertRaisesRegex(audit.AuditFailure, 'orientation'):
            audit.jev_audit(rows, scores[::-1], {})

    def test_content_matching(self):
        refs = [dict(id=i, chosen=['a'], rejected=['b', 'c', 'd'], subset='Math', num_correct=1, prompt=p)
                for i, p in enumerate(['p', 'q'])]
        trace = dict(id=[1, 9], scores=[[0, 1, 0, 0], [1, 0, 0, 0]], text=[[p + a for a in 'abcd'] for p in 'qp'],
                     subset=['Math', 'Math'], num_correct=[1, 1])

        def renderer(model, p, a):
            return p + a

        self.assertEqual(audit.align_text(refs, trace, 'm', renderer), ({0: 0, 1: 1}, 1))
        trace['text'][1][0] = 'invalid'
        with self.assertRaisesRegex(audit.AuditFailure, 'unmatched'):
            audit.align_text(refs, trace, 'm', renderer)

    def test_end_to_end_synthetic(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from when_judges_agree.templates import render
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            data = root / 'data'
            data.mkdir()

            def put(name, rows):
                with (data / name).open('w', newline='') as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)

            tr = dict(id=9, chosen=['a'], rejected=['b', 'b', 'd'], subset='Math', num_correct=1, prompt='p')
            pq.write_table(pa.Table.from_pylist([tr]), root / 'rb2_gold.parquet')
            for m in audit.TEXT:
                (root / f'rb2_{m}.json').write_text(json.dumps(dict(id=[9], num_correct=[1], subset=['Math'],
                    text=[[render(m, 'p', x) for x in 'abbd']], scores=[[1, 1, 0, 0]])))
            put('rb.csv', [dict(item=audit.digest(['Math', 'p', list('abbd')]), group=audit.digest('p'),
                           category='Math', gold=0, v1=-1, v2=-1, v3=-1)])
            refs = [dict(id='x', query='<image>\nq', response=['a', 'b'], human_ranking=[0, 1], image=dict(bytes=b'img'))]
            pq.write_table(pa.Table.from_pylist(refs), root / 'test-00000-of-00001.parquet')
            (root / 'results.json').write_text(json.dumps(dict(rows=[dict(id='x', first_is_better=True,
                p_first_better=0.5, domain='hallucination', order_agree=False)])))
            row = example()
            unmatched = dict(row, id='y')
            item = audit.digest(['x', 'img/povid/path', 'q', ['a', 'b']])
            other = audit.digest(['y', 'img/povid/path', 'q', ['a', 'b']])
            with ZipFile(root / 'inference_results.zip', 'w') as z:
                for m, stem in audit.ARCHIVES.items():
                    text = json.dumps({'0': row}) + '\n' + json.dumps(unmatched) + '\n'
                    z.writestr('infer_results/' + stem + '.jsonl', '' if m == 'QwenMax' else text)
            put('panel_exclusions.csv', [dict(category='Hallucination', item_id='y', status='unmatched', item_hash=other)])
            put('panel_cohort.csv', [dict(category='Hallucination', item_id='x', reference='A', test_row=0,
                p_first='0.5', order_agree=0, source='povid', item_hash=item, image_group=audit.digest(b'img'),
                GPT4o='A', Claude35='A', Llama='A', InternVL='A', QwenMax='')])
            put('displayed_runs.csv', [dict(test_row=0, judge=m, run=1, file_line=1, order='BA', number=2, choice='A')
                for m in audit.ARCHIVES if m != 'QwenMax'])
            put('vl.csv', [dict(item=item, group=audit.digest(b'img'), category='Hallucination', test_row=0,
                                gold=0, v1=0, v2=0, v3=-1, votes='AA-', winner='-', support=0, error='')])
            expected = dict(
                text_join=dict(verified_vote_rows=1, incomplete=1, majority=0),
                id_differences=dict(sorted_counts=[0, 0, 0]),
                ties=dict(in_scope=1, removed=0),
                repeated_rejected=dict(rows_with_repeated_rejected_text=1),
                jev_alignment=dict(ordered_ids_and_orientations=1, aligned_tie_indices=[0]),
                archive_flags=dict(aligned_runs=4, all_prompt_flags_checked=8, unmatched=1),
            )
            with patch.object(audit, 'verify_pins'), patch.object(audit, 'EXPECTED', expected):
                r = audit.audit(root, root)
                self.assertEqual(r['status'], 'PASS', r)
                self.assertEqual(r['checks'][-1]['observed']['absent_sequences']['QwenMax'], 1)
                expected['id_differences']['sorted_counts'] = [0, 10, 10]
                self.assertEqual(audit.audit(root, root)['status'], 'REVIEW')
                expected['ties']['removed'] = 33
                self.assertEqual(audit.audit(root, root)['status'], 'FAIL')
                with (data / 'vl.csv').open('a') as f:
                    f.write((data / 'vl.csv').read_text().splitlines()[1] + '\n')
                self.assertIn('Duplicate key', audit.audit(root, root)['error'])


def example():
    return dict(id='x', response=['a', 'b'], query='q', image_path='img/povid/path', ranking=[0, 1],
                meta=dict(filter_prompt='Answer 1: b\n\nAnswer 2: a', random_number=1,
                          filter_number = 2, flag_status='agree'))


if __name__ == '__main__':
    unittest.main()
