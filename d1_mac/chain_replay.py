"""Compare Blend and Chain on paired from-rest OEM stair trajectories.

    python -m d1_mac.chain_replay .mac-cache/chain --only BL56 BV38
    node d1_mac/conditional_replay_frames.cjs .mac-cache/chain/D1-Chain.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Chain.mp4

Add CHL/CHV or CRL/CRV identifiers to replay independent cases. Keep the
exported assets local. All measurements below are read-only and post hoc.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .blend_replay import GROUPS, evaluated, verify_tracks
from .chain_cases import Blend, cases, FOCUS, ROOT
from .chain_drive import ACTIONS
from .conditional_replay import assets, compare, DT, export, traction

TITLES = ('上轮 · 动态时域权重', '本轮 · 多步动作与扭矩分配')
WINDOW = 10


def extra_controls(g):
    if not g.in_recovery or g.settle_age < 2 or not hasattr(g, 'chain_action'):
        return {}
    action = int(g.chain_action)
    prediction, value = float(g.front_prediction), float(g.chain_value)
    rate = tuple(map(float, g.rate_pair))
    share = float(g.drive_share)
    if (g.chain_action != action or not 0 <= action < len(ACTIONS) or prediction < 0 or len(rate) != 2
            or not all(map(math.isfinite, (prediction, value, *rate)))
            or not (share == -1 or 0 <= share <= 1)):
        raise ValueError('Invalid multi-step action or torque split')
    return dict(chainAction=action, prediction=prediction, chainValue=value,
                ratePair=rate, driveShare=share)


def physical_sample(p):
    """One 2 ms sample before any rectification or averaging over a command."""
    front, rear = traction(p)
    # qfrc_actuator is at the joint. Each axle has two driven wheel joints.
    tau = p.d.qfrc_actuator[9:22:4].reshape(2, 2)
    a, b = tau.sum(axis=1)
    pa, pb = np.maximum(tau, 0.).sum(axis=1)
    useful = max(0., min(front, front+rear))*p.m.opt.timestep
    return front, rear, a, b, pa, pb, useful


def drive_meter(sim, on_sample=None):
    original = sim.sensors.record
    samples = []
    pending = None

    def record(p, action):
        original(p, action)
        samples.append(physical_sample(p))
        if on_sample is not None:
            on_sample(p, *samples[-1][:2])

    def flush(initial):
        nonlocal pending
        if initial:
            front, rear, a, b, pa, pb, _ = physical_sample(sim.p)
            impulse = 0.
        else:
            if len(samples) != 10:
                raise ValueError('Incomplete physics tick')
            front, rear, a, b, pa, pb, _ = np.mean(samples, axis=0)
            impulse = sum(q[-1] for q in samples)
            samples.clear()
        if sim.p.applied_share != pending:
            raise ValueError('Torque request bypassed the one-tick delay')
        pending = sim.p.pending_share
        return dict(frontTraction=float(front), rearTraction=float(rear),
                    frontTorque=float(a), rearTorque=float(b), frontUsefulNs=float(impulse),
                    delayedShare=sim.p.applied_share, transferred=float(sim.p.transferred),
                    positiveShare=float(pa/(pa+pb)) if pa+pb > 1.e-8 else None,
                    **extra_controls(sim.grip))

    sim.sensors.record = record
    return flush


def windows(frames, records, previous=None, *, extra=()):
    """Join each forecast to its original 200 ms interval, including the FIFO."""
    for i, f in enumerate(frames):
        if ('mode' in f) != ('chainAction' in f):
            raise ValueError('Decision and measurement disagree on recovery phase')
        if 'mode' not in f:
            continue
        r = records[f['decisionNumber']-1]
        state = {k: f[k] for k in ('chainAction', 'prediction', 'chainValue', *extra)}
        if not f['chosen']:
            if any(r[k] != v for k, v in state.items()):
                raise ValueError('Forecast changed during a held action')
            continue
        current = frames[i:i+WINDOW]
        earlier = previous[i:i+WINDOW] if previous is not None else []
        if (not math.isclose(r['decisionTime'], f['t']-DT)
                or not math.isclose(current[-1]['t'], r['decisionTime']+len(current)*DT)
                or any(a['t'] != b['t'] for a, b in zip(current, earlier))):
            raise ValueError('Invalid decision timestamp')
        r.update(state, ratePair=f['ratePair'], driveShare=f['driveShare'],
                 windowEnd=current[-1]['t'], ticks=len(current),
                 realized=sum(q['frontUsefulNs'] for q in current))
        if previous is not None:
            r.update(previousTicks=len(earlier),
                     previousRealized=sum(q['frontUsefulNs'] for q in earlier) if earlier else None)


def verify_motor(row, data, *, previous=False, suffix=lambda d: ()):
    """Cross-check independent 500 Hz probes against the evaluation, not just outcomes."""
    prefix = 'prior_' if previous else ''
    choices = data['previousDecisions' if previous else 'decisions']
    if row[prefix+'choices'] != [[d['pose'], d['mode'], d['chainAction'], d['chainValue'], d['prediction'],
                                  *d['blend'], *d['tractionValues'], *suffix(d)] for d in choices]:
        raise ValueError('Chain actions or predictions differ from evaluation')
    for r, (tick, _, measured, complete) in zip(choices, row[prefix+'forecasts'], strict=True):
        if (not math.isclose(r['decisionTime'], tick*DT) or (r['ticks'] == WINDOW) != complete
                or not math.isclose(r['realized'], measured, abs_tol=1.e-10, rel_tol=1.e-12)):
            raise ValueError('Front traction window differs from evaluation')
    current = data['tracks'][0 if previous else 1]
    frames = current['frames']
    current.update(requested=sum(f['delayedShare'] is not None for f in frames),
                   moved=sum(f['transferred'] > 0. for f in frames),
                   transfer=sum(f['transferred'] for f in frames))
    if (any(current[k] != row[prefix+k] for k in ('requested', 'moved'))
            or not math.isclose(current['transfer'], row[prefix+'transfer'], abs_tol=1.e-12, rel_tol=1.e-12)):
        raise ValueError('Motor torque redistribution differs from evaluation')


def paired(row, actor, parts, split):
    data = compare(row, actor, parts, previous=Blend, labels=TITLES, probe=drive_meter)
    data.update(multi=True, chain=True, actions=ACTIONS, dataset=GROUPS[split])
    verify_tracks(data, row)
    old, new = data['tracks']
    windows(new['frames'], data['decisions'], old['frames'])
    verify_motor(row, data)
    return data


def collection(names, actor, sig, parts):
    return [paired(row, actor, parts, split) for row, split in evaluated(names, sig, cases, ROOT)]


if __name__ == '__main__':
    from .grip_chain import Chain, signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=list(FOCUS))
    args = parser.parse_args()
    source, text, count = assets()
    sig = signatures()
    pairs = collection(args.only, Chain, sig, count)
    if signatures() != sig:
        raise ValueError('Model changed during recording')
    export(pairs, source, text, args.out, 'D1-Chain.html')
