r"""Replay D1 braking on the same four 8 cm steps from rest in two controllers.

At the repository root, after building the driving site and recording the
paired trials, run these commands. The labelled cases are selected offline.
No case ID or reference metric enters either control policy.

out=.mac-cache/margin-film
node d1_mac/grip_replay.mjs "$site" "$out/web" --margin-all
python -m d1_mac.margin_replay "$out" --workers 2 --web "$out/web" \
    --extra CL48 NV43 HL23 HL60 HL67 HV10 HV13 HV54 HV56 HV83 HL30 HV22 HL29 HV17 HV27 HL36

# The 42 pairs cover the previous failures, native regressions from the archive and first 192 trials,
# changes in held-out success in both engines and three shared finishes.
# Export V54, V60, CL48 and RC81 as a local silent video.
node d1_mac/power_replay_frames.cjs "$out/D1-Margin.html" "$out/frames" --frames --cases=0,1,22,38
ffmpeg -framerate 20 -i "$out/frames/%04d.png" -an -c:v libx264 -pix_fmt yuv420p "$out/D1-Margin.mp4"

# Standalone native subset. Use L/V for fixed/changing grip, N for the prior
# independent cohort, and H for this release's held-out episodes.
python -m d1_mac.margin_replay "$out/short" --only V54 V60 NL13 NL90
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path

from .grip_axle import Axle
from .joint_replay import read, recorded
from .power_replay import build
from .wide_replay import verify


def label(row):
    group = {'transfer':'T', 'confirmation':'C', 'blind':'', 'unseen':'N', 'independent':'H'}
    road = {'brake':'B', 'moving':'V', 'fresh':'L'}
    return group[row['batch']] + road[row['group']] + str(row['index'])


def choose(only, extra, previous_only):
    cases = read('stair_traction/archive.json')['rows']
    cases.extend(dict(c,batch='unseen') for c in read('stair_traction/blind.json')['rows'])
    archive = [None]*len(cases) if previous_only else read('stair_margin/archive.json')['rows']
    pool = {}
    for r,c in zip(cases,archive,strict=True):
        name = label(r)
        if name in pool:
            raise ValueError('Duplicate '+name)
        if c is not None:
            for k in ('domain','start','end','onset_s','duration_s','batch','group','index'):
                if r[k]!=c[k]:
                    raise ValueError((name,k))
            verify(name,c['previous'],r['current'])
        row = dict(r,previous=r['current'],current=None) if c is None else c
        pool[name] = dict(row,index=name,command=r['start'])
    failed = [name for name,row in pool.items() if not row['previous']['passed']]
    focus = ['V54','V60','TB44','CV14','NL13','NL90']
    if len(failed)!=22 or not set(focus)<=set(failed):
        raise ValueError('Mismatched 7ccd2de case archive')
    names = only or focus + [name for name in failed if name not in focus] + extra
    if len(set(names))!=len(names):
        raise ValueError('Choose unique episodes')
    if any(name.startswith('H') for name in names):
        for r in read('stair_margin/blind.json')['rows']:
            name = label(r)
            if name in pool:
                raise ValueError('Duplicate '+name)
            pool[name] = dict(r,index=name,command=r['start'])
    return [pool[name] for name in names]


def capture(case,version):
    if version=='previous':
        actor = Axle
    else:
        from .grip_margin import Margin
        actor = Margin
    # A snapshot is taken at t=0. The initial command delay precedes step().
    enabled = [False]*(1+case['domain']['delay'])
    class Meter(actor):
        def step(self,body,speed,edges,delta,axle,force):
            y = super().step(body,speed,edges,delta,axle,force)
            enabled.append(bool(self.braking>=.01 and self.coord_gain>0.))
            return y
    Meter.__name__ = actor.__name__
    ref = case[version]
    row = json.loads(recorded(case,Meter,ref))
    frames = row['frames']
    profile = frames[0]['profile']
    rises = [x for (x0,h0),(x,h) in zip(profile,profile[1:]) if x==x0 and h>h0]
    for f,active in zip(frames,enabled,strict=True):
        f['reserveWindow'] = active
        f['speedWindow'] = rises[0]-.5<=f['x']<=rises[-1]+.5
    requests = [f['request'] for f in frames if f['reserveWindow']]
    stats = dict(frames=len(requests),wheel_cap_ms=20*sum(max(r[2],r[5])>=4.99 for r in requests))
    for axle,k in [('front',2),('rear',5)]:
        for tag,sign in [('cap',1),('neg',-1)]:
            stats[axle+'_'+tag+'_ms'] = 20*sum(sign*r[k]>=4.99 for r in requests)
        stats[axle+'_abs_ms'] = stats[axle+'_cap_ms'] + stats[axle+'_neg_ms']
        gap = sum(5.-abs(r[k]) for r in requests)/len(requests) if requests else 5.
        if axle+'_gap' in ref and not math.isclose(gap,ref[axle+'_gap'],abs_tol=1e-8):
            raise ValueError((case['index'],axle,'headroom mismatch'))
    for field,value in stats.items():
        if field in ref and value!=ref[field]:
            raise ValueError((case['index'],field,value,ref[field]))
    errors = [f['forwardSpeed']-f['setpoint'] for f in frames if f['speedWindow']]
    rmse = math.sqrt(sum(v*v for v in errors)/len(errors))
    if not math.isclose(rmse,ref['speed_rmse_mps'],abs_tol=1e-8):
        raise ValueError((case['index'],rmse,ref['speed_rmse_mps']))
    ordered = sorted(map(abs,errors))
    q = .95*(len(ordered)-1)
    p95 = (1.-q%1)*ordered[math.floor(q)] + (q%1)*ordered[math.ceil(q)]
    for key,value in [('peak_error_mps',ordered[-1]),('p95_mps',p95)]:
        if not math.isclose(value,ref[key],abs_tol=1e-8):
            raise ValueError((case['index'],key,'speed mismatch'))
    row.update(speedRMSE=rmse,reserveStats=stats)
    return json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--web',type=Path,help='Append paired WASM replays made by grip_replay.mjs')
    p.add_argument('--workers',type=int,default=1)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--only',nargs='+')
    selection.add_argument('--extra',nargs='+',default=[])
    group = p.add_mutually_exclusive_group()
    group.add_argument('--previous-only',action='store_true')
    group.add_argument('--current-only',action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases = choose(args.only,args.extra,args.previous_only)
    pair = [args.out/'old.json',args.out/'new.json']
    with ProcessPoolExecutor(args.workers) as pool:
        for path,version in zip(pair,('previous','current')):
            if (args.previous_only and version=='current') or (args.current_only and version=='previous'):
                continue
            with path.open('w') as f:
                f.writelines(pool.map(capture,cases,repeat(version)))
    if not args.previous_only:
        web = [args.web/'old.json',args.web/'new.json'] if args.web else None
        build(None,pair,args.out/'D1-Margin.html',baseline='7ccd2de',web=web)


if __name__=='__main__':
    main()
