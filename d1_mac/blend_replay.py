"""Replay the two frozen 8 cm stair policies on their original OEM meshes.

    python -m d1_mac.blend_replay .mac-cache/blend --only HL0 HV36
    node d1_mac/conditional_replay_frames.cjs .mac-cache/blend/D1-Blend.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Blend.mp4

Additional BL/BV and TL/TV identifiers select independent and confirmation runs.
The generated HTML embeds the meshes, viewer and both trajectories for offline
playback. Keep these OEM assets local.
"""
import argparse
import json
import math
from pathlib import Path

from .blend_samples import cases, FOCUS, ROOT
from .conditional_replay import assets, compare, export
from .grip_horizon import Horizon
from .horizon_replay import allocations, decision_records

TITLES = ('上轮 · 固定时域权重', '本轮 · 动态时域权重')
GROUPS = {'hard': '历史难例', 'blind': '独立测试', 'confirm': '独立复测'}


def trace(frames, fixed=None):
    """Attach model outputs to the exact decision step, including held commands."""
    records = decision_records(frames)
    for f in frames:
        if 'mode' not in f:
            continue
        if fixed is not None:
            if 'blend' in f or 'tractionValues' in f:
                raise ValueError('Expected a fixed-weight baseline')
            f['blend'] = fixed
        values = dict(blend=f['blend'])
        if fixed is None:
            values.update(tractionValues=f['tractionValues'])
        r = records[f['decisionNumber']-1]
        if f['chosen']:
            r.update(values)
        elif any(v != r[k] for k, v in values.items()):
            raise ValueError('Weights or traction values changed during a held action')
    return records


def paired(row, actor, parts, split):
    data = compare(row, actor, parts, previous=Horizon, labels=TITLES)
    weights = Horizon().params[:3]
    fixed = tuple(w/sum(weights) for w in weights)
    data.update(multi=True, adaptiveWeights=True, fixedWeights=fixed, dataset=GROUPS[split])
    return verify_tracks(data, row, fixed)


def verify_tracks(data, row, fixed=None):
    """Compare the two captured decision matrices with the frozen evaluation."""
    for i, key in enumerate(('prior', 'decisions')):
        track = data['tracks'][i]
        records = trace(track['frames'], None if i else fixed)
        matrix = [[0]*4 for _ in range(2)]
        for r in records:
            matrix[r['pose']][r['mode']] += 1
        if matrix != row[key]:
            raise ValueError('Recorded actions differ from evaluation for '+row['name'])
        data['decisions' if i else 'previousDecisions'] = records
        forces = row['new_force' if i else 'old_force']
        if (len(forces) != 5 or not all(math.isfinite(v) and v >= 0 for v in forces)
                or forces[0]+forces[1] <= 0):
            raise ValueError('Invalid front/rear traction impulses for '+row['name'])
        track.update(allocations=allocations(track['frames']), decisions=len(records),
                     tractionImpulses=forces)
    return data


def evaluated(names, sig, source, root):
    if not names or len(names) != len(set(names)):
        raise ValueError('Select distinct case names')
    selected = {}
    for split in GROUPS:
        expected = list(source(split))
        if not any(c['name'] in names for c in expected):
            continue
        report = json.loads((root/(split+'.json')).read_text())
        if report['weights'] != sig:
            raise ValueError('Changed model since evaluation of '+split)
        for c, row in zip(expected, report['rows'], strict=True):
            if any(row[k] != v for k, v in c.items()):
                raise ValueError('Changed evaluation input for '+c['name'])
            if c['name'] in names:
                selected[c['name']] = row, split
    missing = set(names)-selected.keys()
    if missing:
        raise ValueError('Unknown cases '+', '.join(sorted(missing)))
    return [selected[n] for n in names]


def collection(names, actor, sig, parts):
    return [paired(row, actor, parts, split) for row, split in evaluated(names, sig, cases, ROOT)]


if __name__ == '__main__':
    from .grip_blend import Blend, signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=list(FOCUS))
    args = parser.parse_args()
    source, text, count = assets()
    sig = signatures()
    pairs = collection(args.only, Blend, sig, count)
    if signatures() != sig:
        raise ValueError('Model changed during recording')
    export(pairs, source, text, args.out, 'D1-Blend.html')
