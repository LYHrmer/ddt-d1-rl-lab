r"""Recompute d90ff48 and the joint policy on paired native stair episodes.

The two standard groups contain every previous failure. Additional comparison
IDs must be present in the new evaluation and use the same physical inputs.
Keep OEM meshes and rendered media local.

python -m d1_mac.joint_replay "$out/constant" --group constant
python -m d1_mac.joint_replay "$out/braking" --group braking
node d1_mac/grip_replay.mjs "$out/site" "$out/web" --joint
python -m d1_mac.power_replay --baseline d90ff48 \
    --stairs "$out/constant/old.json" "$out/constant/new.json" --out "$out/D1-Joint.html"
python -m d1_mac.power_replay --baseline d90ff48 \
    --stairs "$out/braking/old.json" "$out/braking/new.json" \
    --web "$out/web/old.json" "$out/web/new.json" --out "$out/D1-Deceleration.html"

python -m d1_mac.joint_replay "$out/extra" --group extra --workers 2 \
    --ids novel16 variable39 novel3 variable23 variable8 novel14
node d1_mac/grip_replay.mjs "$out/site" "$out/web-extra" --joint-extra confirm:48 confirm:53 confirm:57 confirm:71
python -m d1_mac.power_replay --baseline d90ff48 \
    --stairs "$out/extra/old.json" "$out/extra/new.json" \
    --web "$out/web-extra/old.json" "$out/web-extra/new.json" --out "$out/D1-Independent.html"

python -m d1_mac.joint_replay "$out/regress" --group extra --workers 2 \
    --ids brake46 ramp-fresh30 ramp-fresh32 ramp-moving21
python -m d1_mac.power_replay --baseline d90ff48 \
    --stairs "$out/regress/old.json" "$out/regress/new.json" --out "$out/D1-Brake46.html"

python -m d1_mac.joint_replay "$out/clips" --group extra --workers 2 \
    --ids brake8 brake20 moving26 variable39 variable23
node d1_mac/grip_replay.mjs "$out/site" "$out/web-clips" --joint-extra braking:19 confirm:53
python -m d1_mac.power_replay --baseline d90ff48 \
    --stairs "$out/clips/old.json" "$out/clips/new.json" \
    --web "$out/web-clips/old.json" "$out/web-clips/new.json" --out "$out/film.html"
node d1_mac/power_replay_frames.cjs "$out/film.html" "$out/frames" --frames
ffmpeg -framerate 20 -i "$out/frames/%04d.png" -an -c:v libx264 -pix_fmt yuv420p "$out/D1-Joint.mp4"
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path

from .grip_brake import Transfer
from .wide_replay import RESULTS, record, verify


def read(name):
    return json.loads((RESULTS/name).read_text())


def rename(row):
    if 'start' not in row:
        return row
    return dict(row, command=row['start'], index=row['group']+str(row['index']))


def archive():
    held = read('grip_wide/evaluation.json')['held']
    transfer = read('stair_wide/transfer.json')['rows']
    rows = [dict(r,previous=r['current'],current=None) for r in held]
    for g in ('steady','brake'):
        rows.extend(dict(rename(r),previous=r['wide']) for r in transfer if r['group']==g)
    failed = [r for r in rows if not r['previous']['passed']]
    if len(failed)!=31 or sum('end' in r for r in failed)!=11:
        raise ValueError('Mismatched d90ff48 history')
    return failed


def extra_case(name):
    # The old steady audit also used fresh/moving identifiers. Qualify all
    # new ramps to avoid quietly replaying those historical constant trials.
    if name.startswith(('ramp-fresh','ramp-moving','brake')):
        changes = read('stair_joint/transfer.json')['rows']
        ref = name.removeprefix('ramp-')
        r, = [rename(r) for r in changes if r['group']+str(r['index'])==ref]
        return dict(r,index=name)
    p = read('grip_joint/evaluation.json')
    r, = [r for r in p['history']+p['held'] if r['index']==name]
    return r


def choose(group, names, previous_only):
    if group=='extra':
        if previous_only or not names or len(names)!=len(set(names)):
            raise ValueError('Extra comparisons require unique evaluated IDs')
        return [extra_case(name) for name in names]
    if names:
        raise ValueError('Select named cases with --group extra')
    rows = [r for r in archive() if ('end' in r)==(group=='braking')]
    if previous_only:
        return rows
    # Require both trajectories to match the paired measurements.
    ref = 'grip_joint/evaluation.json' if group=='constant' else 'stair_joint/transfer.json'
    data = read(ref)
    archive_rows = data['history'] if group=='constant' else [rename(r) for r in data['rows']]
    for row in rows:
        c, = [r for r in archive_rows if row['index']==r['index'] and row['domain']==r['domain']]
        for k in ('command','end','onset_s','duration_s'):
            if c.get(k)!=row.get(k):
                raise ValueError('Command mismatch for '+row['index'])
        verify(row['index'],c['previous'],row['previous'])
        row.update(previous=c['previous'],current=c['current'])
    return rows


def recorded(case, controller, expected):
    # Log the six residuals from the final policy call. These are requests
    # before actuator delay, not estimates of measured joint positions.
    requests = []
    class Logged(controller):
        def step(self, body, speed, edges, delta, axle, force):
            action = super().step(body, speed, edges, delta, axle, force)
            sample = {'request': list(map(float,action))}
            if 'end' in case and hasattr(self,'coord_phase'):
                sample['frontMM'], sample['rearMM'] = [float(v)*1000 for v in self.coord_phase]
            requests.append(sample)
            return action

    Logged.__name__ = controller.__name__
    item = json.loads(record(case, Logged, expected))
    frames = item['frames']
    first = 1 + case['domain'].get('delay',0)
    if len(requests)+first != len(frames):
        raise ValueError((case['index'],len(requests),len(frames),first))
    default = {'request': [0.]*6}
    if 'frontMM' in requests[0]:
        default.update(frontMM=0.,rearMM=0.)
    for f, sample in zip(frames, [default]*first + requests, strict=True):
        f.update(sample)
    if expected and 'stages' in expected:
        for j, stage in enumerate(expected['stages']):
            if stage['active']!=item['stages'][j] or not math.isclose(
                    stage['upward_Ns'], frames[-1]['stepNs'][j], abs_tol=1e-7):
                raise ValueError((case['index'], j, 'stage mismatch'))
    return json.dumps(item, separators=(',',':'), allow_nan=False)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--group', choices=('constant','braking','extra'), required=True)
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument('--previous-only', action='store_true')
    policies.add_argument('--current-only', action='store_true')
    a = parser.parse_args()
    rows = choose(a.group, a.ids, a.previous_only)
    a.out.mkdir(parents=True,exist_ok=True)
    versions = [] if a.current_only else [('old','previous',Transfer)]
    if not a.previous_only:
        from .grip_coord import Coordinated
        versions.append(('new','current',Coordinated))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name,key,cls in versions:
            stream = pool.map(recorded, rows, repeat(cls), [r[key] for r in rows])
            with (a.out/(name+'.json')).open('w') as f:
                f.writelines(stream)


if __name__=='__main__':
    main()
