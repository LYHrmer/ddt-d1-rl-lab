"""Replay archived Task A *forward commands* on the local 4 cm D1 step.

Run from the Mac checkout with the published NumPy actors:
    .venv_mac/bin/python -m d1_mac.atec_commands ../D1-ATEC

The matching Task A checkout is a sibling directory or ATEC_ROOT. Its compact
fixture records the source commit, line numbers and raw command[0] values.
A full checkout also enables --check-source to verify every selected log row.

These are 2 Hz diagnostic samples. Hold each for 25 controller ticks (0.5 s).
Keep the existing 0.2 s settling, 5.6 s drive and 1.2 s braking windows, so
the twelfth command lasts only 0.1 s. The two entry/rough pairs overlap.
"recovery" names a source interval. Only forward speed transfers, including
when unchanged during visual recovery. The straight-line simulation generates
its own depth and contacts. It does not replay source images, yaw or poses.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .atec_bridge import ATEC, Actor, episode
from .step_env import BRAKE, DT, N, START, Plant, scene
from .atec_bridge import load_base, PUBLISHED

FIXTURE = ATEC / 'task_a/tools/d1g2_taska_commands.json'
MODES = ('p1', 'p0', 'original_timing')


def profiles(check_source=False):
    """Return each sample window as a timeline indexed by Mac control tick."""
    data = json.loads(FIXTURE.read_text())
    stride = data['sample_stride_steps']
    if (data['field'], data['units'], data['control_dt_s'], stride) != ('command[0]', 'm/s', DT, 25):
        raise ValueError('Incompatible Task A command schema or timebase')
    if (START, BRAKE, N) != (10, 290, 350):
        raise ValueError('Recheck replay windows for this D1 controller')
    cases = []
    for run, record in data['runs'].items():
        source = ATEC / 'task_a/evidence' / run / 'trace.jsonl'
        if check_source:
            with source.open() as stream:
                lines = stream.readlines()
        for clip in record['clips']:
            first = clip['first_line']
            step = clip['first_step']
            vx = np.asarray(clip['vx'], dtype=np.float64)
            if first < 1 or step != 1 + (first-1)*stride or vx.shape != (12,) or not np.all((0 <= vx) & (vx <= 1)):
                raise ValueError(f'Invalid command window in {run} at line {first}')
            if check_source:
                for offset, value in enumerate(vx):
                    row = json.loads(lines[first-1+offset])
                    if row['step'] != step + offset*stride or row['command'][0] != value:
                        raise ValueError(f'Source mismatch at {source}:{first+offset}')
            cmd = np.zeros(N)
            cmd[START:BRAKE] = np.repeat(vx, stride)[:BRAKE-START]
            cmd.flags.writeable = False
            cases.append((dict(run=run, segment=clip['segment'], first_line=first,
                               last_line=first+len(vx)-1, first_step=step,
                               vx_start_mps=vx[0], vx_end_mps=vx[-1]), cmd))
    if len(cases) != 8 or len({(m['run'], m['segment']) for m, _ in cases}) != 8:
        raise ValueError('Expected eight distinct Task A windows')
    return cases


def run_batch(out, seeds=(41, 42, 43), check_source=False, weights=PUBLISHED):
    cases = profiles(check_source)
    out.mkdir(exist_ok=True,parents=True)
    p = Plant(scene())
    rows = []
    for seed in seeds:
        base = load_base(weights / f'p0-{seed}.npz')
        actor = Actor(weights / f'p1-{seed}.npz')
        for metadata, commands in cases:
            for x0 in (1.15, 1.30, 1.45):
                for mode in MODES:
                    result, _, _ = episode(p, base, actor, mode, x0, commands)
                    result.pop('speed')  # The timeline lives in the shared fixture.
                    rows.append(dict(seed=seed, **metadata, **result))
        print(f'Finished seed {seed}', flush=True)
    with (out / 'commands.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        subset = [r for r in rows if r['mode'] == mode]
        park = sum(r['park_pass'] for r in subset)
        active = sum(r['active_pass'] for r in subset)
        print(f'{mode}  park {park}/{len(subset)}  active {active}/{len(subset)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='Destination for commands.csv')
    parser.add_argument('--check-source', action='store_true', help='Compare samples against both original JSONL files')
    parser.add_argument('--weights',type=Path,default=PUBLISHED)
    args = parser.parse_args()
    run_batch(args.out, check_source=args.check_source,weights=args.weights)
