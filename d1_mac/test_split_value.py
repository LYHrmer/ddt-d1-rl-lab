"""Evaluate three native policies on identical full-length D1 ramps.

python -m d1_mac.test_split_value .mac-cache/value_eval baseline --workers 3
python -m d1_mac.test_split_value .mac-cache/value_eval paired --workers 3
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

from .effect_cases import HARD, GUARDS, KEYS, ROOT as PRIOR, audit, archive, history, previous
from .grip_effect import Effect, signatures as effect_weights
from .grip_settle import Settle
from .phase_diagnostics import compare
from .reserve_cases import fresh
from .select_phase import save
from .settle_diagnostics import paired as paired_interval
from .test_phase import comparison
from .test_settle import summary

ROOT = PRIOR.parent / 'stair_split_value'
SEED = 8327190


def archived():
    """Preserve the previous test inputs and check reproducibility of both baselines."""
    records = []
    for split in ('focus', 'blind'):
        d = json.loads((PRIOR / (split + '.json')).read_text())
        if d['weights'] != effect_weights():
            raise ValueError('Effect baseline changed')
        records.extend(d['rows'])
    return records


def cases():
    old = archived()
    focus = {r['name']: r for r in old[:len(HARD) + len(GUARDS)]}
    failed = [r for r in old[len(focus):] if not r['current']['passed']]
    if set(focus) != set(HARD + GUARDS) or len(failed) != 19:
        raise ValueError('Unexpected historical set')
    for family, rows in [('failed', failed), ('hard', [focus[k] for k in HARD]),
                         ('guards', [focus[k] for k in GUARDS])]:
        for r in rows:
            yield dict({k: r[k] for k in (*KEYS, 'name')}, family=family)
    used = {json.dumps(r['domain'], sort_keys=True)
            for r in [*old, *archive().values(), *previous().values(), *history().values()]}
    for c in fresh(SEED, n=96):
        key = json.dumps(c['domain'], sort_keys=True)
        if key in used:
            raise ValueError('Overlapping independent ramp')
        used.add(key)
        name = ('SV' if c['group'] == 'moving' else 'SL') + str(c['index'])
        yield dict(c, name=name, batch='split_value', family='blind')


def baseline(c):
    prev, before = audit(c, Effect)
    old, earlier = audit(c, Settle)
    return dict(c, previous=prev, before=before, settle=old, earlier=earlier)


def check_inputs(rows):
    prior = {r['name']: r for r in archived()}
    for r, case in zip(rows, cases(), strict=True):
        if not all(r[k] == v for k, v in case.items()):
            raise ValueError('Changed ramp ' + case['name'])
        if case['family'] != 'blind':
            old = prior[case['name']]
            if (r['previous'], r['before'], r['settle'], r['earlier']) != (
                    old['current'], old['after'], old['previous'], old['before']):
                raise ValueError('Baseline mismatch ' + case['name'])


def reference(work, workers):
    work.mkdir(exist_ok=True, parents=True)
    weights = effect_weights()
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for r in pool.map(baseline, cases()):
            rows.append(r)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    check_inputs(rows)
    if weights != effect_weights():
        raise ValueError('Changed weights')
    save(work / 'reference.json', dict(weights=weights, rows=rows))


def evaluate(c):
    from .grip_split_value import SplitValue
    counts = dict(decisions=0, pose=0, drive=0, joint=0)

    class Observed(SplitValue):
        def choose_channels(self, obs):
            choice = super().choose_channels(obs)
            counts.update(decisions=self.decisions, pose=self.pose_changes, drive=self.drive_changes,
                          joint=counts['joint'] + int(all(choice)))
            return choice

    # Only pass physical inputs and the command schedule into the fresh rollout.
    result, events = audit({k: c[k] for k in KEYS}, Observed)
    if not (counts['pose'] or counts['drive']) and (result != c['settle'] or events != c['earlier']):
        raise ValueError('Unexplained deviation from Settle ' + c['name'])
    return dict(c, current=result, after=events, channels=counts)


def contrast(rows, independent):
    metrics = summary(rows)
    # Use the displayed case identifiers, even for trials from older generations.
    metrics['fixed'] = [r['name'] for r in rows if not r['previous']['passed'] and r['current']['passed']]
    metrics['lost'] = [r['name'] for r in rows if r['previous']['passed'] and not r['current']['passed']]
    metrics['remaining'] = [r['name'] for r in rows if not r['current']['passed']]
    if independent and metrics['matched']:
        metrics['ci'] = compare(rows, 'previous')
        matched = [r for r in rows if r['current']['passed'] and r['previous']['passed']]
        for field in ('upward_Ns', 'peak_pitch_deg'):
            metrics['ci'][field] = paired_interval(
                [[r['previous'][field], r['current'][field]] for r in matched])
    return metrics


def report(rows, independent):
    """Keep every pair's common successes separate from three-way comparisons."""
    groups = {'all': rows}
    key = 'group' if independent else 'family'
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    effect, settle, three, channels = {}, {}, {}, {}
    for k, subset in groups.items():
        effect[k] = contrast(subset, independent)
        settle[k] = contrast([dict(r, previous=r['settle'], before=r['earlier']) for r in subset],
                             independent)
        three[k] = comparison(subset, ('settle', 'previous', 'current'))
        channels[k] = {
            key: dict(count=sum(r['channels'][key] for r in subset),
                      trials=sum(r['channels'][key] > 0 for r in subset))
            for key in ('decisions', 'pose', 'drive', 'joint')
        }
    return dict(groups=effect, vs_settle=settle, three_way=three, channels=channels, rows=rows)


def paired(work, workers):
    from .grip_split_value import signatures
    data = json.loads((work / 'reference.json').read_text())
    if data['weights'] != effect_weights():
        raise ValueError('Stale reference')
    check_inputs(data['rows'])
    weights = signatures()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, data['rows']))
    focus = report([r for r in rows if r['family'] != 'blind'], False)
    blind = report([r for r in rows if r['family'] == 'blind'], True)
    if weights != signatures() or data['weights'] != effect_weights():
        raise ValueError('Changed weights during evaluation')
    ROOT.mkdir(exist_ok=True, parents=True)
    save(ROOT / 'closed.json',
         dict(reference='6797ebc', weights=weights, baseline_weights=data['weights'],
              policies=dict(previous='Effect', current='SplitValue', settle='Settle'),
              seeds=[SEED, SEED+1], bootstrap=dict(seed=916707, replicates=5000),
              focus=focus, blind=blind))
    for split, results in [('focus', focus), ('blind', blind)]:
        for group, s in results['groups'].items():
            print(split, group, 'n', s['n'], 'passed', s['previous']['passed'],
                  s['current']['passed'], 'active4', s['previous']['active4'], s['current']['active4'])


class ClosedLoopTests(unittest.TestCase):
    def test_inputs(self):
        rows = list(cases())
        self.assertEqual(len(set(r['name'] for r in rows)), 227)
        self.assertEqual(len({json.dumps(r['domain'], sort_keys=True) for r in rows
                              if r['family'] == 'blind'}), 192)
        for g in ('moving', 'fresh'):
            self.assertEqual(sum(r['family'] == 'blind' and r['group'] == g for r in rows), 96)

    def test_closed(self):
        from .grip_split_value import signatures
        d = json.loads((ROOT / 'closed.json').read_text())
        self.assertEqual(d['weights'], signatures())
        self.assertEqual(d['baseline_weights'], effect_weights())
        check_inputs(d['focus']['rows'] + d['blind']['rows'])
        for split in ('focus', 'blind'):
            subset = d[split]
            self.assertEqual(subset, report(subset['rows'], split == 'blind'))
            for r in subset['rows']:
                e = r['after']
                self.assertLessEqual(e['exits'] + e['forced'], e['entered'])
                self.assertLessEqual(e['rapid'], e['exits'])
                c = r['channels']
                self.assertLessEqual(c['joint'], min(c['pose'], c['drive']))
                self.assertLessEqual(c['pose'] + c['drive'] - c['joint'], c['decisions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('stage', choices=('baseline', 'paired'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'baseline':
        reference(args.work, args.workers)
    else:
        paired(args.work, args.workers)


if __name__ == '__main__':
    main()
