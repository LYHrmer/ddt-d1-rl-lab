"""Replay both policies and verify the two independent 200 ms forecast clocks.

    python -m d1_mac.delta_replay .mac-cache/delta --only CHL20 CHV46
    node d1_mac/conditional_replay_frames.cjs .mac-cache/delta/D1-Delta.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Delta.mp4

Append DXL/DXV or DRL/DRV case names for held-out comparisons. Keep the
self-contained HTML and the embedded OEM assets local.
"""
import argparse
import math
from pathlib import Path

from .blend_replay import GROUPS, allocations, evaluated, trace, verify_tracks
from .chain_eval import evaluate
from .chain_replay import ACTIONS, drive_meter, verify_motor, windows
from .conditional_replay import DT, assets, compare, export, full_trial
from .delta_cases import FOCUS, ROOT, cases
from .grip_chain import Chain
from .grip_delta import heads, predict

TITLES = ('上轮 Chain · 离散动作', '本轮 Delta · 连续动作')


def continuous(g):
    if not g.in_recovery or g.settle_age < 2 or not hasattr(g, 'delta_action'):
        return {}
    front, rear, share = map(float, g.delta_action)
    std = float(g.traction_std)
    if (not -1.35 <= front <= 1.35 or not -1.35 <= rear <= 1.35
            or not (share == -1. or .22 <= share <= .78)
            or not math.isfinite(std) or std < 0.):
        raise ValueError('Invalid continuous axle request or traction uncertainty')
    return dict(deltaAction=(front, rear, share), tractionStd=std)


def counter(sim):
    """Measure both axles' forward impulses at 500 Hz, before averaging."""
    profile = sim.world.profile
    edges = [x for (x0,z0),(x,z) in zip(profile, profile[1:]) if x == x0 and z > z0]
    if len(edges) != 4:
        raise ValueError('Expected four rising edges')
    start, end = edges[0]-.5, edges[-1]+.5
    forward = [0., 0.]

    def integrate(p, front, rear):
        if start <= p.d.qpos[0] <= end:
            for axis, force in enumerate((front, rear)):
                forward[axis] += max(0., force) * p.m.opt.timestep

    capture = drive_meter(sim, integrate)

    def flush(initial):
        # Signed angular velocities of two wheels on each axle at the end
        # of the simulation tick, independent of the controller's targets.
        front, rear = sim.p.d.qvel[9:22:4].reshape(2, 2).mean(axis=1)
        return dict(capture(initial), **continuous(sim.grip), frontRate=float(front),
                    rearRate=float(rear), frontNs=float(forward[0]), rearNs=float(forward[1]))

    return flush


def check(row, data):
    verify_tracks(data, row)
    for prior in (True, False):
        track = data['tracks'][0 if prior else 1]
        records = data['previousDecisions' if prior else 'decisions']
        windows(track['frames'], records, extra=() if prior else ('deltaAction', 'tractionStd'))
        if prior:
            verify_motor(row, data, previous=True)
        else:
            verify_motor(row, data, suffix=lambda d: (*d['deltaAction'], d['tractionStd']))
        for key, expected in zip(('frontNs', 'rearNs'), track['tractionImpulses'][:2], strict=True):
            if not math.isclose(track['frames'][-1][key], expected, abs_tol=1.e-9, rel_tol=1.e-12):
                raise ValueError('Reintegrated propulsion impulse differs from evaluation')
    return data


def intervention(records):
    """Use the first non-neutral decision, never select by outcome.

    On an entirely neutral trajectory, try the first distinct Chain proposal.
    """
    for i, d in enumerate(records):
        if tuple(d['deltaAction']) != ACTIONS[0]:
            return i, 0
    for i, d in enumerate(records):
        if d['chainAction'] != 0:
            return i, d['chainAction']
    return None


def change_once(actor, index, action):
    """Change one actual motor command, then use the normal closed loop."""
    class OneDecision(actor):
        seen_decisions = 0

        def choose_motor(self, state):
            n = self.seen_decisions
            self.seen_decisions += 1
            if n != index:
                return super().choose_motor(state)
            k, q, j = Chain.choose_motor(self, state)
            x = (*state, *ACTIONS[k], q, j)
            self.delta_action = ACTIONS[action]
            net = self.delta_net
            gain, _, mu, std = predict(heads(net, x), [self.delta_action], net['calibration'])
            self.traction_std = float(std[0])
            return k, float(gain[0]), float(mu[0])
    return OneDecision


def branch(data, row, actor, parts):
    """Verify the shared physical prefix including the one-tick actuator FIFO."""
    choice = intervention(data['decisions'])
    if choice is None:
        return
    index, action = choice
    fork = data['decisions'][index]
    alt = change_once(actor, index, action)
    case = evaluate(dict(row, index=row['name'], command=row['start']), actor=alt,
                    details=lambda g: (*g.delta_action, g.traction_std))
    left = full_trial(case, 'current', alt, parts, counter)
    base = left.pop('base')
    if dict(base, roadDomain=row['domain']) != data['base']:
        raise ValueError('Unexpected terrain in single-action branch')
    frames = left['frames']
    right = data['tracks'][1]['frames']
    records = trace(frames)
    windows(frames, records, extra=('deltaAction', 'tractionStd'))
    d = records[index]
    tick = round(fork['decisionTime']/DT)
    if (d['decisionTime'] != fork['decisionTime'] or d['chainAction'] != fork['chainAction']
            or d['deltaAction'] != ACTIONS[action] or d['deltaAction'] == fork['deltaAction']
            or frames[:tick+1] != right[:tick+1]):
        raise ValueError('Mismatched single-action intervention')
    physical = ('poses', 'speed', 'frontNs', 'rearNs', 'delayedShare', 'frontTorque', 'rearTorque')
    if any(frames[tick+1][k] != right[tick+1][k] for k in physical):
        raise ValueError('First motion diverged before FIFO delivery')
    if not all(math.isclose(frames[-1][k], x, abs_tol=1.e-9, rel_tol=1.e-12)
               for k, x in zip(('frontNs', 'rearNs'), case['new_force'][:2], strict=True)):
        raise ValueError('Mismatched counterfactual impulses')
    verify_motor(case, dict(decisions=records, tracks=[{}, left]),
                 suffix=lambda d: (*d['deltaAction'], d['tractionStd']))
    left.update(label='对照 · 仅一次改为 A'+str(action), allocations=allocations(frames),
                decisions=len(records), tractionImpulses=case['new_force'])
    data['branch'] = dict(index=index, action=action, tick=tick, track=left, records=records)


def paired(row, actor, parts, split):
    data = compare(row, actor, parts, previous=Chain, labels=TITLES, probe=counter)
    data.update(multi=True, chain=True, delta=True, actions=ACTIONS, dataset=GROUPS[split])
    check(row, data)
    if row['name'] in FOCUS:
        branch(data, row, actor, parts)
    return data


def collection(names, actor, sig, parts):
    return [paired(row, actor, parts, split) for row, split in evaluated(names, sig, cases, ROOT)]


if __name__ == '__main__':
    from .grip_delta import Delta, signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=list(FOCUS))
    args = parser.parse_args()
    source, text, count = assets()
    sig = signatures()
    pairs = collection(args.only, Delta, sig, count)
    if signatures() != sig:
        raise ValueError('Model changed during recording')
    export(pairs, source, text, args.out, 'D1-Delta.html')
