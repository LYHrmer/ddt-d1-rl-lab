"""Offline value learning for three successive motor commands in the WASM driver."""
import argparse
import json
from pathlib import Path

import numpy as np

from .split_value_targets import GAP
from .train_horizon_web import utility
from .train_split_value import forest

SEED = 871604
TREES = 20


def returns(arm):
    """Intermediate state costs, realized traction and terminal traversal."""
    scores = []
    for key in ('short', 'medium', 'third', 'full'):
        r = arm[key]
        front, rear, front_brake, rear_brake, oppose, f2, r2, usable = r['traction']
        traction = (.026 * usable - .020 * max(0., rear - front)
                    - .022 * (front_brake + rear_brake) - .04 * oppose
                    - .00005 * (f2 + r2))
        scores.append(utility(r, key == 'full') + traction)
    # Prefix scores are cumulative; the terminal term includes all subsequent
    # responses, including a fall after the policy has relinquished control.
    value = sum(w * v for w, v in zip((.16, .18, .24, .42), scores, strict=True))
    return [value, scores[0], arm['short']['traction'][7], arm['third']['traction'][7]]


def fit(out):
    trials = [t for name in ('labels', 'extra') for p in range(3)
              for t in json.loads((out / f'{name}{p}.json').read_text())]
    trials.sort(key=lambda t: t['index'])
    if [t['index'] for t in trials] != list(range(304)):
        raise ValueError('Incomplete or duplicate collection')
    plans = trials[0]['plans']
    assert all(t['plans'] == plans for t in trials)
    samples = [s for t in trials for s in t['samples']]
    x = np.asarray([s['x'] for s in samples])
    y = np.asarray([[returns(a) for a in s['arms']] for s in samples])
    assert x.shape[1] == 31 and y.shape[1:] == (5, 4)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    delta = y[:, 1:, :2] - y[:, :1, :2]
    model = dict(version=1, plans=plans)
    # The first two forward-biased plans have identical first pulses.
    # Share the 200 ms predictions rather than learning fictitious differences.
    assert np.array_equal(y[:, 1, 1:3], y[:, 2, 1:3])
    for j, name in enumerate(('sequence', 'instant')):
        model[name] = [forest(x, delta[:, a, j], True, SEED + 5*j + a, balance=True)[:TREES]
                       for a in range(4) if j != 1 or a != 1]
    for j, name in ((2, 'front'), (3, 'usable')):
        # Train directly in impulse units. Undo the shared forest's tanh
        # preprocessing beforehand and restore the units at inference.
        scale = max(1., 1.1 * float(y[:, :, j].max()))
        assert np.all(y[:, :, j] >= 0)
        model[name + 'Scale'] = scale
        model[name] = [forest(x, GAP*np.arctanh(y[:, a, j]/scale), False,
                              SEED + 5*j + a)[:TREES] for a in range(5) if j != 2 or a != 2]
    model['meanFront'] = y[:, :, 2:4].mean(axis=(0, 1)).tolist()
    changed = sum(len({a['full']['passed'] for a in s['arms']}) > 1 for s in samples)
    reversal = (delta[:, :, 0] * delta[:, :, 1] < 0) & (np.abs(delta).max(axis=2) >= GAP)
    complete = sum(a['pulses'] == 30 for s in samples for a in s['arms'])
    report = dict(trajectories=len(trials), decisions=len(samples), branches=5*len(samples),
                  outcomeChanged=changed, fullSequences=complete, reversals=reversal.sum(axis=0).tolist(),
                  high=(np.abs(delta) >= GAP).sum(axis=0).tolist())
    print(report)
    report['trials'] = [dict(index=t['index'], c=t['c'], rows=[
        dict(ticks=s['ticks'], policy=s['policy'], targets=[returns(a) for a in s['arms']],
             passed=[a['full']['passed'] for a in s['arms']]) for s in t['samples']]) for t in trials]
    report['presets'] = [t for t in trials if t['index'] in (8, 41, 85, 113)]
    for name, data in [('heads', model), ('training', report)]:
        (out / f'{name}.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    fit(parser.parse_args().out)
