"""Cross-check reconstructed votes against the seven original release files.

The checker shares the paper's chat templates but independently matches candidate
content, interprets scores and decodes archived display swaps. It has no network
access and reports only counts, row numbers, status and digests.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile


TEXT = ('tulu', 'skywork_qwen', 'internlm')
ARCHIVES = {
    'GPT4o': 'gpt-4o-1023', 'Claude35': 'claude-3-5-sonnet-20240620-1023_full',
    'QwenMax': 'qwen-vl-max-0809-1025', 'Llama': 'meta-llama-Llama-3.2-11B-Vision-Instruct-1024',
    'InternVL': 'InternVL2-8B-1023',
}
CATEGORIES = {'povid': 'Hallucination', 'rlhf-v': 'Hallucination', 'rlaif-v': 'Hallucination',
              'reasoning_tasks': 'Reasoning', 'vlfeedback': 'General', 'wildvision-battle': 'General'}
EXPECTED = {
    'text_join': {'per_judge': dict.fromkeys(TEXT, 1865), 'verified_vote_rows': 1763,
                  'incomplete': 10, 'three_way': 119, 'majority': 1634},
    'id_differences': {'sorted_counts': [0, 10, 10]},
    'ties': {'raw': 1865, 'removed': 102, 'in_scope': 1763},
    'repeated_rejected': {'rows_with_repeated_rejected_text': 3},
    'jev_alignment': {'ordered_ids_and_orientations': 1247, 'aligned_fields': 1194,
                      'exact_ties_in_release': 6, 'aligned_exact_ties': 4,
                      'aligned_tie_indices': [143, 182, 232, 821]},
    'archive_flags': {'comparisons': 1250, 'aligned': 1194, 'unmatched': 55, 'conflicts': 1,
                      'aligned_runs': 56014, 'complete_trios': 1171,
                      'aligned_categories': {'General': 180, 'Hallucination': 729, 'Reasoning': 285}},
}
OLD_ONLY = {'id_differences', 'repeated_rejected'}
PIN_SET = '865848e1742c0fe4f8ef9d8f8039807c7bdc18b9d13a2d5fc021c51d3ff69893'


class AuditFailure(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise AuditFailure(message)


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()


def verify_pins(folder, pins):
    specs = json.loads(Path(__file__).with_name('sources.json').read_text(encoding='utf-8'))
    frozen = sorted((v['filename'], v['sha256']) for v in specs)
    require(digest(frozen) == PIN_SET, 'Unexpected source manifest. Check the release.')
    for name, wanted in frozen:
        path = folder / name
        require(path.is_file(), f'Missing {name}')
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(actual == wanted, f'Input digest mismatch for {name}')
        pins[name] = actual


def csv_index(path, *keys):
    result = {}
    with path.open(encoding='utf-8', newline='') as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            k = tuple(row[key] for key in keys)
            require(k not in result, f'Duplicate key in {path.name}, line {n}')
            result[k] = row
    return result


def score_vote(scores):
    values = []
    for val in scores:
        if isinstance(val, list):
            require(len(val) == 1, 'Non-scalar score in text trace')
            val = val[0]
        values.append(float(val))
    require(values, 'Empty score vector')
    if not all(map(math.isfinite, values)):
        return -1
    top = max(values)
    return values.index(top) if values.count(top) == 1 else -1


def align_text(refs, trace, model, render):
    n = len(refs)
    require(all(len(trace[k]) == n for k in ('text', 'id', 'num_correct', 'scores', 'subset')),
            f'{model} trace dimensions')
    lookup = {}
    for i, ref in enumerate(refs):
        rendered = tuple(render(model, ref['prompt'], ans) for ans in ref['chosen'] + ref['rejected'])
        key = ref['subset'], ref['num_correct'], rendered
        require(key not in lookup, f'{model} duplicated reference key at row {i}')
        lookup[key] = i
    votes = {}
    mismatches = 0
    for j, inputs in enumerate(trace['text']):
        key = trace['subset'][j], trace['num_correct'][j], tuple(inputs)
        require(key in lookup, f'{model} unmatched or duplicated trace at row {j}')
        i = lookup.pop(key)
        mismatches += str(trace['id'][j]) != str(refs[i]['id'])
        scores = trace['scores'][j]
        require(len(scores) == len(inputs), f'{model} score count at row {j}')
        votes[i] = score_vote(scores)
    require(not lookup, f'{model} incomplete join')
    return votes, mismatches


def text_audit(raw, data, refs, render, record):
    keep = {i: r for i, r in enumerate(refs) if r['subset'] != 'Ties'}
    duplicates = overlap = 0
    for i, r in keep.items():
        require((len(r['chosen']), len(r['rejected']), r['num_correct']) == (1, 3, 1),
                f'Text candidate counts at row {i}')
        duplicates += len(set(r['rejected'])) < 3
        overlap += r['chosen'][0] in r['rejected']
    record('ties', raw=len(refs), removed=len(refs) - len(keep), in_scope=len(keep))
    record('repeated_rejected', rows_with_repeated_rejected_text=duplicates,
           rows_with_chosen_in_rejected=overlap)
    votes, differences = {}, {}
    for model in TEXT:
        tr = json.loads((raw / f'rb2_{model}.json').read_bytes())
        votes[model], differences[model] = align_text(refs, tr, model, render)
    record('id_differences', sorted_counts=sorted(differences.values()), per_judge=differences)
    rows = csv_index(data / 'rb.csv', 'item')
    incomplete = three_way = 0
    for i, r in keep.items():
        choices = [votes[m][i] for m in TEXT]
        if -1 in choices:
            incomplete += 1
        elif len(set(choices)) == 3:
            three_way += 1
        key = digest([r['subset'], r['prompt'], r['chosen'] + r['rejected']])
        row = rows.pop((key,), {})
        require(row and row['category'] == r['subset'] and row['gold'] == '0'
                and row['group'] == digest(r['prompt'])
                and all(int(row[f'v{j}']) == votes[m][i] for j, m in enumerate(TEXT, 1)),
                f'Text decision mismatch at reference row {i}')
    require(not rows, 'Extra rb.csv records')
    record('text_join', per_judge={m: len(votes[m]) for m in TEXT},
           verified_vote_rows=len(keep), incomplete=incomplete, three_way=three_way,
           majority=len(keep) - incomplete - three_way)


def key_of(r):
    return r['id'], r['query'].removeprefix('<image>\n'), tuple(r['response'])


def jev_audit(refs, scores, cohort):
    require(len(refs) == len(scores), 'JEV and VL test lengths differ')
    for i, (r, s) in enumerate(zip(refs, scores, strict=True)):
        rank = r['human_ranking']
        require(r['id'] == s['id'] and sorted(rank) == [0, 1]
                and (rank[0] == 0) == s['first_is_better'] and 0 <= s['p_first_better'] <= 1,
                f'JEV sequence, orientation or score at test row {i}')
    ties = []
    for row in cohort.values():
        i = int(row['test_row'])
        require(0 <= i < len(refs), 'Invalid test index')
        s = scores[i]
        require(str(s['id']) == row['item_id'] and s['domain'] == row['category'].lower()
                and row['reference'] == ('A' if s['first_is_better'] else 'B')
                and s['p_first_better'] == Decimal(row['p_first'])
                and int(s['order_agree']) == int(row['order_agree']), f'JEV fields at row {i}')
        if s['p_first_better'] == Decimal('0.5'):
            ties.append(i)
    return dict(ordered_ids_and_orientations=len(refs), aligned_fields=len(cohort),
                exact_ties_in_release=sum(s['p_first_better'] == Decimal('0.5') for s in scores),
                aligned_exact_ties=len(ties), aligned_tie_indices=sorted(ties))


def decode(record, where):
    meta = record['meta']
    a, b = record['response']
    orders = [order for order, x, y in [('AB', a, b), ('BA', b, a)]
              if f'Answer 1: {x}\n\nAnswer 2: {y}' in meta['filter_prompt']]
    require(len(orders) == 1 and int(orders[0] == 'BA') == meta['random_number'],
            f'Prompt order mismatch or ambiguity at {where}')
    order = orders[0]
    rank, pick = record['ranking'], meta['filter_number']
    require(sorted(rank) == [0, 1] and pick in (-1, 1, 2), f'Invalid ranking or choice at {where}')
    vote = 'x' if pick == -1 else order[pick - 1]
    flag = 'doesntMatch' if vote == 'x' else ('agree' if vote == 'AB'[rank[0]] else 'reject')
    require(flag == meta['flag_status'], f'Agreement flag mismatch at {where}')
    return order, pick, vote


def read_archive(path):
    items, runs = {}, defaultdict(list)
    with ZipFile(path) as archive:
        for model, stem in ARCHIVES.items():
            with archive.open(f'infer_results/{stem}.jsonl') as lines:
                for i, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r and set(r) == {'0'}:
                        r = r['0']
                    if not r:
                        continue
                    h = digest([r['id'], r['image_path'], r['query'], r['response']])
                    meta = (key_of(r), r['ranking'], r['image_path'].split('/')[1])
                    require(items.setdefault(h, meta) == meta, f'Conflicting {model} record {i}')
                    runs[h, model].append((i, *decode(r, f'{model} line {i}')))
    return items, runs


def trio_decision(seqs, score):
    counts = [seqs[m].count('B') - seqs[m].count('A') for m in ('GPT4o', 'Claude35')]
    counts.append(Decimal('0.5') - score)
    votes = ''.join('A' if n < 0 else 'B' if n > 0 else '-' for n in counts)
    winner = '-' if '-' in votes else ('A' if votes.count('A') >= 2 else 'B')
    return votes, winner


def archive_audit(path, data, refs, scores, cohort):
    lookup = defaultdict(list)
    for i, r in enumerate(refs):
        lookup[key_of(r)].append(i)
    items, runs = read_archive(path)
    freq = Counter(x[0] for x in items.values())
    displayed = csv_index(data / 'displayed_runs.csv', 'judge', 'file_line')
    rejected = csv_index(data / 'panel_exclusions.csv', 'item_hash')
    trios = csv_index(data / 'vl.csv', 'test_row')
    totals = Counter()
    counts = Counter()
    missing = Counter()
    categories = Counter()
    for h, (key, rank, source) in items.items():
        matches = lookup[key]
        require(len(matches) <= 1 and (not matches or freq[key] == 1), 'Ambiguous VL content key')
        task = CATEGORIES[source]
        if not matches or rank != refs[matches[0]]['human_ranking']:
            reason = 'unmatched' if not matches else 'label_conflict'
            entry = rejected.pop((h,), {})
            require(entry and entry['category'] == task and entry['item_id'] == str(key[0])
                    and entry['status'] == reason, 'VL exclusion mismatch')
            totals[reason] += 1
            continue
        i = matches[0]
        row = cohort.pop((str(i),), {})
        image = digest(refs[i]['image']['bytes'])
        require(row and row['source'] == source and row['category'] == task and row['item_hash'] == h
                and row['image_group'] == image, f'VL cohort mismatch at row {i}')
        seqs = {}
        for model in ARCHIVES:
            seq = []
            for j, (line, order, n, pick) in enumerate(runs[h, model], 1):
                expected = dict(test_row=str(i), judge=model, run=str(j), file_line=str(line),
                                order=order, number=str(n), choice=pick)
                require(displayed.pop((model, str(line)), None) == expected,
                        f'Displayed vote mismatch at {model} line {line}')
                seq.append(pick)
                counts[model] += 1
            missing[model] += not seq
            seqs[model] = ''.join(seq)
            require(row[model] == seqs[model], f'{model} sequence mismatch at row {i}')
        votes, winner = trio_decision(seqs, scores[i]['p_first_better'])
        k = 0 if winner == '-' else votes.count(winner)
        v = trios.pop((str(i),), {})
        require(v and v['votes'] == votes and v['winner'] == winner and v['item'] == h
                and v['group'] == image and v['category'] == task and int(v['gold']) == rank[0]
                and int(v['support']) == k and v['error'] == ('' if not k else str(int(winner != row['reference'])))
                and all(int(v[f'v{j}']) == 'AB'.find(x) for j, x in enumerate(votes, 1)),
                f'VL decision mismatch at row {i}')
        categories[task] += 1
        totals['aligned'] += 1
        totals['complete'] += k > 0
    require(not any((displayed, rejected, cohort, trios)), 'Extra VL records in derived files')
    return dict(comparisons=len(items), aligned=totals['aligned'], unmatched=totals['unmatched'],
                conflicts=totals['label_conflict'], aligned_runs=sum(counts.values()),
                complete_trios=totals['complete'], aligned_runs_per_judge=dict(counts),
                absent_sequences=dict(missing), aligned_categories=dict(categories),
                all_prompt_flags_checked=sum(map(len, runs.values())))


def audit(raw, work):
    checks = {
        key: dict(id=key, scope='historical' if key in OLD_ONLY else 'current',
                  expected=value, observed={}, status='NOT_RUN')
        for key, value in EXPECTED.items()
    }
    report = dict(status='FAIL', pins={}, checks=list(checks.values()), error=None)

    def record(key, **obs):
        target = checks[key]
        ok = all(obs.get(k) == v for k, v in target['expected'].items())
        target.update(observed=obs, status='PASS' if ok else 'REVIEW' if key in OLD_ONLY else 'FAIL')

    current = None
    try:
        verify_pins(raw, report['pins'])
        import pyarrow.parquet as pq
        from .templates import render
        data = work / 'data'
        current = 'text_join'
        text_audit(raw, data, pq.read_table(raw / 'rb2_gold.parquet').to_pylist(), render, record)
        current = 'jev_alignment'
        refs = pq.read_table(raw / 'test-00000-of-00001.parquet').to_pylist()
        scores = json.loads((raw / 'results.json').read_bytes(), parse_float=Decimal)['rows']
        cohort = csv_index(data / 'panel_cohort.csv', 'test_row')
        record(current, **jev_audit(refs, scores, cohort))
        current = 'archive_flags'
        record(current, **archive_audit(raw / 'inference_results.zip', data, refs, scores, cohort))
        statuses = {c['status'] for c in checks.values()}
        require(statuses <= {'PASS', 'REVIEW'}, 'Count mismatch or incomplete check. Inspect checks.')
        report['status'] = 'REVIEW' if 'REVIEW' in statuses else 'PASS'
    except Exception as exc:
        if current and checks[current]['status'] == 'NOT_RUN':
            checks[current]['status'] = 'FAIL'
        if isinstance(exc, (AuditFailure, ImportError)):
            report['error'] = str(exc)
        elif isinstance(exc, FileNotFoundError):
            report['error'] = 'File missing: ' + Path(exc.filename).name
        else:
            report['error'] = f'{type(exc).__name__} during {current or "pin verification"}'
    return report
