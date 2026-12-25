r"""Reproduce the original #46 slowdown and its current policy from rest.

Run from the repository root with the Mac environment and local OEM meshes.
The interactive file embeds its own geometry and both measured pose streams.

out=.mac-cache/reserve-film
python -m d1_mac.reserve_replay "$out"
node d1_mac/power_replay_frames.cjs "$out/D1-Reserve.html" "$out/frames" --frames
ffmpeg -framerate 20 -i "$out/frames/%04d.png" -an -c:v libx264 -pix_fmt yuv420p "$out/D1-Reserve.mp4"
"""
import argparse
import json
import math
from pathlib import Path

from .grip_coord import Coordinated
from .joint_replay import extra_case, read, recorded
from .power_replay import build
from .wide_replay import verify


def capture(path, case, policy, reference):
    # The renderer receives only measured poses and commands, never a cached
    # branch of a training simulation. Validate contacts as well as the outcome.
    window = [False]*(1+case['domain']['delay'])
    class Monitored(policy):
        def step(self, body, speed, edges, delta, axle, force):
            output = super().step(body, speed, edges, delta, axle, force)
            window.append(self.braking >= .01 and self.coord_gain > 0.)
            return output

    Monitored.__name__ = policy.__name__
    row = json.loads(recorded(case, Monitored, reference))
    row['speedRMSE'] = reference['speed_rmse_mps']
    for frame, enabled in zip(row['frames'], window, strict=True):
        frame['reserveWindow'] = bool(enabled)
        if max(abs(frame['request'][k]) for k in (2,5)) > 5.000001:
            raise ValueError('Wheel compensation exceeded the assumed ±5 rad/s bound')
    # Use the same active samples and 4.99 rad/s threshold as test_reserve.
    enabled = [f['request'] for f in row['frames'] if f['reserveWindow']]
    if not enabled:
        raise ValueError('Empty slowdown window')
    stats = dict(frames=len(enabled),
                 wheel_cap_ms=20*sum(max(q[2],q[5])>=4.99 for q in enabled),
                 rear_cap_ms=20*sum(q[5]>=4.99 for q in enabled),
                 drive_gap=sum(5.-max(q[2],q[5]) for q in enabled)/len(enabled))
    for key,value in stats.items():
        if key in reference and not math.isclose(value,reference[key],abs_tol=1e-8):
            raise ValueError('Different '+key+' for '+policy.__name__)
    row['reserveStats'] = stats
    path.write_text(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--previous-only', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    case = extra_case('brake46')
    if case['current']['state'] != 'stall' or case['current']['wheel_edge_crossings'] != 12:
        raise ValueError('Expected the third-riser stall in the 4d2b129 archive')
    pair = [args.out/'old.json', args.out/'new.json']
    if args.previous_only:
        capture(pair[0], case, Coordinated, case['current'])
        return
    from .grip_reserve import Reserve
    row = read('stair_reserve/archive.json')['rows'][46]
    for key in ('domain','start','end','onset_s','duration_s'):
        if row[key] != case[key]:
            raise ValueError('Changed #46 input '+key)
    verify(case['index'], row['previous'], case['current'])
    capture(pair[0], case, Coordinated, row['previous'])
    capture(pair[1], case, Reserve, row['current'])
    build(None, pair, args.out/'D1-Reserve.html', baseline='4d2b129')


if __name__ == '__main__':
    main()
