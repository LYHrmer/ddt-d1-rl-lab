"""Fixed-threshold training and action controls, paired with closed.json.

python -m d1_mac.split_value_ablation .mac-cache/stair_split_value --workers 5
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import unittest

from .effect_cases import KEYS
from .grip_split_value import HEADS, ROOT, SplitValue, model, signatures, validate
from .select_phase import save
from .split_value_targets import read
from .test_phase import comparison
from .test_split_value import cases
from .train_feedback import measure
from .train_split_value import fit, make_policy

ARMS = ('uniform', 'near_unweighted', 'no_pose', 'no_drive')


def inputs():
    return [r for r in cases() if r['family'] == 'blind']


def policies(work):
    locked = model()
    limits = [locked['threshold'][k] for k in HEADS]
    train = read(work, 'archive') + read(work, 'extra')
    pooled = train + read(work, 'near')
    if fit(pooled, True) != locked['heads']:
        raise ValueError('Training inputs do not reproduce frozen heads')
    # Fix all decision thresholds, including for the two refits.
    result = dict(uniform=make_policy(fit(train, False), limits),
                  near_unweighted=make_policy(fit(pooled, False), limits))
    for i, head in enumerate(HEADS):
        cutoff = limits.copy()
        cutoff[i] = 1.  # bounded advantage is compared with a strict >
        result['no_' + head] = make_policy(locked['heads'], cutoff)
    return result


def init(variants):
    global POLICIES
    POLICIES = {k: validate(v) for k, v in variants.items()}


def evaluate(job):
    k, c = job
    # Each call builds its own Session, including delay, perception and contact history.
    result, g = measure({f: c[f] for f in KEYS}, SplitValue, value_policy=POLICIES[k])
    if (k == 'no_pose' and g.pose_changes) or (k == 'no_drive' and g.drive_changes):
        raise ValueError('Disabled channel was selected')
    result.update(decisions=g.decisions, pose=g.pose_changes, drive=g.drive_changes)
    return result


def summarize(records, closed):
    rows = []
    for c, r, b in zip(inputs(), records, closed['blind']['rows'], strict=True):
        if any(b[k] != v for k, v in c.items()) or r['name'] != c['name']:
            raise ValueError('Mismatched test case ' + c['name'])
        rows.append(dict(r, group=c['group'], current=b['current']))
    return {group: comparison([r for r in rows if group == 'all' or r['group'] == group],
                              ('current', *ARMS)) for group in ('all', 'fresh', 'moving')}


def run(work, workers):
    signature = signatures()
    variants = policies(work)
    tests = inputs()
    # Different reporting labels, but every physical field and ramp must match.
    for c, pair in zip(tests, read(work, 'blind'), strict=True):
        expected = dict({k: c[k] for k in KEYS}, batch='blind',
                        name=f"blind-{c['group']}-{c['index']}")
        if pair['case'] != expected:
            raise ValueError('Unmatched independent inputs ' + c['name'])
    records = [dict(name=c['name']) for c in tests]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(variants,)) as pool:
        for k in ARMS:
            for row, res in zip(records, pool.map(evaluate, [(k,c) for c in tests]), strict=True):
                row[k] = res
            print(k, sum(r[k]['passed'] for r in records), flush=True)
    source = (ROOT/'closed.json').read_bytes()
    closed = json.loads(source)
    if signatures() != signature or closed['weights'] != signature:
        raise ValueError('Official policy changed')
    groups = summarize(records, closed)
    save(ROOT/'ablation.json', dict(weights=signature, closed_sha256=sha256(source).hexdigest(),
         thresholds={k:v['threshold'] for k,v in variants.items()}, groups=groups, rows=records))
    print(groups['all'])


class AblationTests(unittest.TestCase):
    def test_rebuild(self):
        d = json.loads((ROOT/'ablation.json').read_text())
        source = (ROOT/'closed.json').read_bytes()
        self.assertEqual(d['closed_sha256'], sha256(source).hexdigest())
        self.assertEqual(d['weights'], signatures())
        self.assertEqual(len(d['rows']), 192)
        self.assertEqual(d['groups'], summarize(d['rows'], json.loads(source)))
        for k in ARMS:
            for h in HEADS:
                threshold = 1. if k == 'no_' + h else model()['threshold'][h]
                self.assertEqual(d['thresholds'][k][h], threshold)
                if k == 'no_' + h:
                    self.assertFalse(any(r[k][h] for r in d['rows']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('--workers', type=int, default=5)
    args = p.parse_args()
    run(args.work, args.workers)
