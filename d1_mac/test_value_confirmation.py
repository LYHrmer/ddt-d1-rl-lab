"""Independent from-rest four-policy replication without reopening the selection ramps.

python -m d1_mac.test_value_confirmation .mac-cache/value_confirmation baseline --workers 4
python -m d1_mac.test_value_confirmation .mac-cache/value_confirmation paired --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import unittest

from .effect_cases import KEYS, archive, audit, history, previous
from .grip_effect import signatures as effect_weights
from .grip_split_value import signatures
from .reserve_cases import fresh
from .select_phase import save
from .test_phase import comparison
from .test_split_value import ROOT, baseline, cases, contrast, evaluate

SEED = 2914836
ARMS = ('settle', 'effect', 'split', 'balanced')


def scenarios():
    used = {json.dumps(r['domain'], sort_keys=True) for r in
            [*cases(), *archive().values(), *history().values(), *previous().values()]}
    for c in fresh(SEED, n=96):
        key = json.dumps(c['domain'], sort_keys=True)
        if key in used:
            raise ValueError('Overlapping independent trial')
        used.add(key)
        name = ('CV' if c['group'] == 'moving' else 'CL') + str(c['index'])
        yield dict(c, name=name, batch='value_confirmation')


def three(c):
    r = evaluate(baseline(c))
    return dict(c, settle=r['settle'], effect=r['previous'], split=r['current'],
                events=dict(settle=r['earlier'], effect=r['before'], split=r['after']),
                decisions=dict(split=r['channels']))


def frozen():
    return dict(effect=effect_weights(), split=signatures())


def reference(work, workers):
    work.mkdir(exist_ok=True, parents=True)
    weights = frozen()
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for r in pool.map(three, scenarios()):
            rows.append(r)
            if len(rows) % 24 == 0:
                print(len(rows), flush=True)
    if weights != frozen():
        raise ValueError('Weights changed during baseline runs')
    save(work / 'reference.json', dict(weights=weights, rows=rows))


def fourth(r):
    from .grip_split_value import BalancedValue
    counts = dict(decisions=0, pose=0, drive=0, joint=0)

    class Observed(BalancedValue):
        def choose_channels(self, obs):
            choice = super().choose_channels(obs)
            counts['decisions'] += 1
            counts['pose'] += int(bool(choice[0]))
            counts['drive'] += int(bool(choice[1]))
            counts['joint'] += int(all(choice))
            return choice

    m, e = audit({k: r[k] for k in KEYS}, Observed)
    if not (counts['pose'] or counts['drive']) and (m != r['settle'] or e != r['events']['settle']):
        raise ValueError('Deviation from Settle without any alternatives ' + r['name'])
    return dict(r, balanced=m, events=dict(r['events'], balanced=e),
                decisions=dict(r['decisions'], balanced=counts))


def check_inputs(rows):
    for r, c in zip(rows, scenarios(), strict=True):
        if any(r[k] != v for k, v in c.items()):
            raise ValueError('Changed ramp ' + c['name'])


def report(rows):
    """Names in pair keys are ordered as baseline, then tested policy."""
    groups = {}
    for name in ('all', 'fresh', 'moving'):
        subset = [r for r in rows if name == 'all' or r['group'] == name]
        pairs = {}
        for a, b in combinations(ARMS, 2):
            paired_rows = [dict(r, previous=r[a], current=r[b], before=r['events'][a],
                                after=r['events'][b]) for r in subset]
            pairs[a + '_' + b] = contrast(paired_rows, True)
        # Settle and Effect do not implement independent action selectors.
        channels = {}
        for arm in ('split', 'balanced'):
            channels[arm] = {
                channel: dict(count=sum(r['decisions'][arm][channel] for r in subset),
                              trials=sum(r['decisions'][arm][channel] > 0 for r in subset))
                for channel in ('decisions', 'pose', 'drive', 'joint')
            }
        groups[name] = dict(pairs=pairs, common=comparison(subset, ARMS), channels=channels)
    return groups


def paired(work, workers):
    from .grip_split_value import balanced_signatures
    data = json.loads((work / 'reference.json').read_text())
    if data['weights'] != frozen():
        raise ValueError('Stale baseline')
    check_inputs(data['rows'])
    weights = dict(frozen(), balanced=balanced_signatures())
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(fourth, data['rows']))
    if weights != dict(frozen(), balanced=balanced_signatures()):
        raise ValueError('Frozen weights changed')
    groups = report(rows)
    save(ROOT / 'confirmation.json', dict(reference='6797ebc', weights=weights,
         seeds=[SEED, SEED+1], bootstrap=dict(seed=916707, replicates=5000),
         policies=ARMS, groups=groups, rows=rows))
    for name, group in groups.items():
        for arm in ARMS:
            s = group['common'][arm]
            print(name, arm, 'passed', s['passed'], 'active4', s['active4'])


class ConfirmationTests(unittest.TestCase):
    def test_fresh(self):
        from .split_value_samples import scenarios as label_scenarios
        data = list(scenarios())
        self.assertEqual(len({r['name'] for r in data}), 192)
        for g in ('moving', 'fresh'):
            self.assertEqual(sum(r['group'] == g for r in data), 96)
        for c, probe in zip(data, label_scenarios('confirmation'), strict=True):
            self.assertEqual({k: c[k] for k in KEYS if k != 'batch'},
                             {k: probe[k] for k in KEYS if k != 'batch'})

    def test_paired(self):
        from .grip_split_value import balanced_signatures
        d = json.loads((ROOT / 'confirmation.json').read_text())
        self.assertEqual(d['weights'], dict(frozen(), balanced=balanced_signatures()))
        self.assertEqual(d['seeds'], [SEED, SEED+1])
        self.assertEqual(d['policies'], list(ARMS))
        check_inputs(d['rows'])
        self.assertEqual(d['groups'], report(d['rows']))
        for r in d['rows']:
            for arm in ARMS:
                e = r['events'][arm]
                self.assertLessEqual(e['exits'] + e['forced'], e['entered'])
                self.assertLessEqual(e['rapid'], e['exits'])
            for arm in ('split', 'balanced'):
                c = r['decisions'][arm]
                self.assertLessEqual(c['joint'], min(c['pose'], c['drive']))
                self.assertLessEqual(c['pose'] + c['drive'] - c['joint'], c['decisions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('stage', choices=('baseline', 'paired'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.stage == 'baseline':
        reference(args.work, args.workers)
    else:
        paired(args.work, args.workers)


if __name__ == '__main__':
    main()
