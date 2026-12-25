r"""Re-run both policies from rest and present synchronized OEM poses at 50 Hz.

Run from the repository root. No controller sees the test ID. Use separate
archives for the last release's blind trials (L, V), its older transfer (T)
and confirmation (C) sets, and new trials (N). L denotes fixed low grip and V
denotes changing grip. The 48 paired episodes below include 26 native and
13 browser failures of the previous policy, five subsequent regressions on
the archives, and four new independent episodes (two regressions, one fix,
one persistent stall). Set $site to a current drive_build output directory.

out=.mac-cache/axle-film
node d1_mac/grip_replay.mjs "$site" "$out/web" --axle-all
python -m d1_mac.axle_replay "$out" --workers 2 --group all --web "$out/web" \
    --cases TB44 CV14 NL13 NL90 NV8 NV36
node d1_mac/power_replay_frames.cjs "$out/D1-Traction.html" "$out/frames" --frames --cases=5,11,26,32
ffmpeg -framerate 20 -i "$out/frames/%04d.png" -an -c:v libx264 -pix_fmt yuv420p "$out/D1-Traction.mp4"

# Smaller native-only selections
python -m d1_mac.axle_replay "$out/history" --group history
python -m d1_mac.axle_replay "$out/extra" --group extra --cases L19 V0
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path

from .grip_reserve import Reserve
from .joint_replay import read, recorded
from .power_replay import build
from .wide_replay import verify


def label(r, fresh=False):
    prefix = 'N' if fresh else {'confirmation':'C','transfer':'T','blind':''}[r['batch']]
    return prefix + {'fresh':'L','moving':'V','brake':'B'}[r['group']] + str(r['index'])


def choose(group,names,previous_only):
    older = read('stair_reserve/archive.json')['rows']
    last = read('stair_reserve/blind.json')['rows']
    pool = {}
    rows = [] if previous_only else read('stair_traction/archive.json')['rows']
    for i,r in enumerate(older+last):
        key=label(r)
        c=dict(r,index=key,command=r['start'],previous=r['current'],current=None)
        if not previous_only:
            selected=rows[i]
            for field in ['index','group','domain','batch','start','end','onset_s','duration_s']:
                if r[field]!=selected[field]:
                    raise ValueError((key,field))
            verify(key,selected['previous'],r['current'])
            c.update(previous=selected['previous'],current=selected['current'])
        if key in pool:raise ValueError('Duplicate episode')
        pool[key]=c
    if group=='extra' or (group=='all' and names):
        if not names or len(names)!=len(set(names)):
            raise ValueError('Choose unique episodes using --cases')
        if any(k.startswith('N') for k in names):
            for r in read('stair_traction/blind.json')['rows']:
                key=label(r,True)
                pool[key]=dict(r,index=key,command=r['start'])
        if group=='extra':return [pool[k] for k in names]
    elif names:raise ValueError('Use --group extra or all to choose episodes')
    cases=[]
    for key,source in [('blind',last),('history',older)]:
        if group not in ('all',key):continue
        selected=[pool[label(r)] for r in source if not r['current']['passed']]
        for state,n in [('fallen',9),('stall',4)]:
            if sum(c['previous']['state']==state for c in selected)!=n:
                raise ValueError('Expected 9 falls and 4 stalls per original cohort')
        cases.extend(selected)
    for k in names or []:
        if any(c['index']==k for c in cases):raise ValueError('Repeated episode '+k)
        cases.append(pool[k])
    return cases


def capture(c,version):
    if version=='previous':
        actor=Reserve
    else:
        from .grip_axle import Axle
        actor=Axle
    active=[False]*(1+c['domain']['delay'])
    class Measured(actor):
        def step(self,body,speed,edges,delta,axle,force):
            y=super().step(body,speed,edges,delta,axle,force)
            active.append(bool(self.braking>=.01 and self.coord_gain>0.))
            return y
    Measured.__name__=actor.__name__
    ref=c[version]
    row=json.loads(recorded(c,Measured,ref))
    for frame,enabled in zip(row['frames'],active,strict=True):
        frame['reserveWindow']=enabled
    actions=[f['request'] for f in row['frames'] if f['reserveWindow']]
    caps=dict(frames=len(actions),front_cap_ms=20*sum(q[2]>=4.99 for q in actions),
              rear_cap_ms=20*sum(q[5]>=4.99 for q in actions),
              wheel_cap_ms=20*sum(max(q[2],q[5])>=4.99 for q in actions))
    for key,value in caps.items():
        if key in ref and ref[key]!=value:
            raise ValueError((c['index'],key,value,ref[key]))
    # The evaluator computes RMSE from qvel[0]. The live readout is the
    # sensor estimate and should not be used to reconstruct that statistic.
    row.update(speedRMSE=ref['speed_rmse_mps'],reserveStats=caps)
    return json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--group',choices=['blind','history','all','extra'],default='blind')
    p.add_argument('--web',type=Path,help="Optional directory with paired browser traces")
    p.add_argument('--cases',nargs='+')
    p.add_argument('--workers',type=int,default=1)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--previous-only',action='store_true')
    group.add_argument('--current-only',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases=choose(args.group,args.cases,args.previous_only)
    pair=[args.out/'old.json',args.out/'new.json']
    with ProcessPoolExecutor(args.workers) as pool:
        for path,version in zip(pair,('previous','current')):
            if (args.previous_only and version=='current') or (args.current_only and version=='previous'):
                continue
            with path.open('w') as f:
                f.writelines(pool.map(capture,cases,repeat(version)))
    if not args.previous_only:
        web=[args.web/'old.json',args.web/'new.json'] if args.web else None
        build(None,pair,args.out/'D1-Traction.html',baseline='80d58be',web=web)


if __name__=='__main__':main()
