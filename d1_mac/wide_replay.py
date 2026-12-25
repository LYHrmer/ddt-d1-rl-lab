"""Record a synchronized, paired OEM replay on the archived wide-speed roads.

Run from the repository root with the same Mac simulation and wheel geometry
as the evaluation. The dynamics and command for each pair are identical.

python -m d1_mac.wide_replay "$out/stairs" --extra fresh100 fresh4 fresh5 fresh39 moving26 moving27 moving41 moving45
node d1_mac/grip_replay.mjs "$out/site" "$out/web" --wide braking:5 braking:19 braking:20 braking:29 braking:41
python -m d1_mac.power_replay --baseline 09c27a4 \
    --stairs "$out/stairs/old.json" "$out/stairs/new.json" \
    --web "$out/web/old.json" "$out/web/new.json" --out "$out/D1-Wide.html"
node d1_mac/power_replay_frames.cjs "$out/D1-Wide.html" "$out/frames" --frames --cases=0,3,9,23,25,26

python -m d1_mac.wide_replay "$out/brake" --brake-only --brake 0 19 1 20 34 35
python -m d1_mac.power_replay --baseline 09c27a4 \
    --stairs "$out/brake/old.json" "$out/brake/new.json" --out "$out/D1-Braking.html"

Each native file lists the six wide failures followed by the nine confirmation
failures, then --extra IDs and --brake IDs from the paired trials. Keep OEM
meshes local. Use --previous-only to audit the baseline before fitting.
"""
import argparse
from io import StringIO
import json
import math
from pathlib import Path

from .grip_adaptive import Adaptive
from .grip_adaptive_train import road
from .grip_train import run

RESULTS = Path(__file__).parent / 'results'


def cases():
    initial = json.loads((RESULTS / 'grip_adaptive/evaluation.json').read_text())
    repeat = json.loads((RESULTS / 'stair_adaptive/confirmation.json').read_text())
    rows = [r for r in initial['held'] if r['group'] == 'wide'] + repeat['cases']
    failed = [r for r in rows if not r['new']['passed']]
    if len(rows) != 128 or len(failed) != 15 or [r['index'] for r in failed
                                                if r['new']['state'] == 'stall'] != ['repeat39']:
        raise ValueError('Unexpected 09c27a4 test archive')
    return rows, failed


def verify(case, metrics, ref):
    for key in ('passed', 'state', 'seconds', 'peak_pitch_deg', 'wheel_edge_crossings',
                'active_steps', 'upward_Ns', 'front_Ns', 'batteryJ'):
        a, b = metrics[key], ref[key]
        if a != b and not (isinstance(b, float) and math.isclose(a, b, abs_tol=1e-7)):
            raise ValueError((case, key, a, b))


def record(row, controller, ref):
    d, speed, key = row['domain'], row['command'], row['index']
    def ramp(t):
        u = min(1., max(0., (t - row['onset_s']) / row['duration_s']))
        return speed + (row['end'] - speed) * u

    trace = StringIO()
    metrics = run((d, speed, True, False), trace, controller=lambda _: controller(),
                  road=road(d), index=key, audit=True, timeline=True,
                  schedule=ramp if 'end' in row else None)
    if ref is not None:
        verify(key, metrics, ref)
    print(controller.__name__, key, metrics['state'], metrics['active_steps'],
          round(metrics['upward_Ns'], 2), round(metrics['peak_pitch_deg'], 2), flush=True)
    if 'end' not in row:
        return trace.getvalue()
    data = json.loads(trace.getvalue())
    # The simulator applied the requested ramp after the domain start delay.
    # Attach the schedule for the time-axis annotation only after simulation.
    onset = row['onset_s']+.02*d.get('delay',0)
    data['domain'].update(end=row['end'],rampStart=onset,rampEnd=onset+row['duration_s'])
    return json.dumps(data,separators=(',',':'),allow_nan=False)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--extra', nargs='*', default=[],
                        help='Additional wide, repeat, fresh or moving IDs')
    parser.add_argument('--brake', nargs='*', default=[], type=int,
                        help='Indices from results/stair_wide/transfer.json, group brake')
    parser.add_argument('--brake-only', action='store_true', help='Skip the constant-command trials')
    parser.add_argument('--previous-only', action='store_true')
    args = parser.parse_args()
    rows, selected = cases()
    if args.brake_only:
        if not args.brake or args.extra:
            parser.error('--brake-only needs --brake indices and cannot be combined with --extra')
        selected = []
    archive = RESULTS / 'grip_wide/evaluation.json'
    checked = []
    if archive.exists():
        data = json.loads(archive.read_text())
        checked = data['history'] + data['held']
        rows.extend(dict(r, new=r['previous']) for r in data['held'])
    for name in args.extra:
        row, = [r for r in rows if r['index'] == name]
        if row in selected:
            parser.error('Duplicate trial '+name)
        selected.append(row)
    if args.brake:
        transfer = json.loads((RESULTS / 'stair_wide/transfer.json').read_text())
        for i in args.brake:
            trial, = [r for r in transfer['rows'] if r['group']=='brake' and r['index']==i]
            selected.append(dict(trial,index='brake'+str(i),command=trial['start'],new=trial['adaptive']))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'old.json').open('w') as out:
        for row in selected:
            out.write(record(row, Adaptive, row['new']))
    if not args.previous_only:
        from .grip_brake import Transfer
        with (args.out / 'new.json').open('w') as out:
            for row in selected:
                if 'end' in row:
                    out.write(record(row, Transfer, row['wide']))
                    continue
                match = next((r for r in checked if r['index'] == row['index'] and
                              r['domain'] == row['domain'] and r['command'] == row['command']), None)
                if archive.exists() and not match:
                    raise ValueError('Mismatched paired evaluation '+row['index'])
                out.write(record(row, Transfer, match['current'] if match else None))


if __name__ == '__main__':
    main()
