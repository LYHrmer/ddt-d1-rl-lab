"""Rebuild synchronized OEM mesh replays for Conditional and Horizon.

    python -m d1_mac.horizon_replay .mac-cache/horizon --only CV64 blind-L33
    node d1_mac/conditional_replay_frames.cjs .mac-cache/horizon/D1-Horizon.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Horizon.mp4

The first two examples are historical ramps. Append new independent case
names after them for the held-out comparison. Keep generated OEM views local.
"""
import argparse
from pathlib import Path

from .conditional_eval import check
from .conditional_actions import GAINS
from .conditional_replay import assets, compare, export
from .effect_cases import audit, KEYS
from .grip_conditional import Conditional, signatures as previous_signatures
from .horizon_eval import validate
from .horizon_samples import ROOT
from .joint_replay import read
from .split_value_samples import DT

HISTORY = {'CV64': 'archive', 'blind-L33': 'blind'}
TITLES = ('上轮 · 条件动作价值', '本轮 · 多时域动作价值')


def historical(name, actor):
    source = HISTORY[name]
    report = read('stair_conditional/'+source+'.json')
    if report['weights'] != previous_signatures():
        raise ValueError('Changed reference policy')
    check(report['rows'], source)
    prior, = [r for r in report['rows'] if r['name'] == name]
    inputs = {k: prior[k] for k in KEYS}
    current, after = audit(inputs, actor)
    return dict(inputs, name=name, previous=prior['current'], before=prior['after'],
                current=current, after=after)


def decision_records(frames):
    """Trace when a value was computed. A held action keeps its last estimates."""
    records = []
    previous = None
    for f in frames:
        if 'mode' not in f:
            previous = None
            continue
        score = tuple(f['horizons'])
        state = (f['pose'], f['mode'], score)
        if f['chosen']:
            # The snapshot includes the just-completed 20 ms physics step.
            records.append(dict(t=f['t'], decisionTime=round(f['t']-DT, 6),
                                pose=f['pose'], mode=f['mode'], horizons=score))
            previous = state
        elif state != previous:
            raise ValueError('Action or values changed without a new decision')
        f['decisionNumber'] = len(records)
    return records


def allocations(frames):
    """Count learned choices once, not each control tick of a held action."""
    counts = [0] * len(GAINS)
    for f in frames:
        if f.get('chosen'):
            counts[f['mode']] += 1
    return counts


def collection(names, actor, sig, parts):
    if not names or len(names) != len(set(names)):
        raise ValueError('Select distinct case names')
    evaluated = {}
    if any(name not in HISTORY for name in names):
        report = read('stair_horizon/blind.json')
        if report['weights'] != sig:
            raise ValueError('Model differs from held-out evaluation')
        validate(report['rows'], 'blind')
        evaluated.update({r['name']: r for r in report['rows']})
    if (ROOT/'history.json').exists():
        report = read('stair_horizon/history.json')
        if report['weights'] == sig:
            validate(report['rows'], 'history')
            evaluated.update({r['name']: r for r in report['rows'] if r['name'] in HISTORY})
    result = []
    for name in names:
        known = name in HISTORY
        row = historical(name, actor) if known and name not in evaluated else evaluated[name]
        data = compare(row, actor, parts, previous=Conditional, labels=TITLES)
        old, new = data['tracks']
        if any('horizons' in f for f in old['frames']):
            raise ValueError('Unexpected multi-horizon values in baseline')
        records = decision_records(new['frames'])
        if 'choices' in row and row['choices'] != [[r['pose'],r['mode'],*r['horizons']] for r in records]:
            raise ValueError('Recorded horizon decisions differ from the evaluation')
        data.update(multi=True, decisions=records, dataset='历史工况' if known else '独立工况')
        for track, key in zip(data['tracks'], ('prior', 'decisions'), strict=True):
            counts = allocations(track['frames'])
            if key in row and counts != list(map(sum, zip(*row[key], strict=True))):
                raise ValueError('Allocation counts differ from the evaluation')
            track.update(allocations=counts, decisions=sum(counts))
        result.append(data)
    return result


if __name__ == '__main__':
    from .grip_horizon import Horizon, signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=list(HISTORY))
    args = parser.parse_args()
    source, text, count = assets()
    sig = signatures()
    cases = collection(args.only, Horizon, sig, count)
    if sig != signatures():
        raise ValueError('Model changed during recording')
    export(cases, source, text, args.out, 'D1-Horizon.html')
