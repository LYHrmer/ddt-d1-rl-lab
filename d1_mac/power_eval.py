"""Paired camera→PPO→physics trials, deployment meters and full-resolution replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .drive_server import Session, DT
from .jump_score import audit
from .traction_policy import observe

HERE = Path(__file__).parent
RESULT = HERE/'results/jump_power'
FIELDS = ('batteryJ','peakW','peak100W','positiveJ','overloadJ')


def run(site,engine,previous,suite='eval',dt=60):
    cmd = ['node',str(HERE/'test_nav_cross.mjs'),str(site),'--set='+suite,'--dt='+str(dt),'--strict']
    if engine=='native':
        cmd += ['--native','--trace']
    if previous:
        cmd += ['--previous']
    stream = subprocess.check_output(cmd,env=dict(os.environ,PYTHON=sys.executable))
    return [json.loads(line) for line in stream.splitlines()]


def film(row,out):
    session = Session('nav_hub',challenge=row['challenge'])
    p = session.p
    frames = []
    for j,frame in enumerate(row['trace']):
        assert abs(p.d.qpos[0]-frame['x'])<1e-7
        if not j:
            frames.append(session.snapshot())
            frames[-1]['force'] = observe(p)[0]
        if j+1==len(row['trace']):
            break
        session.command(frame['cmd'],p.tick*DT)
        for _ in range(row['dt']//20):
            session.step(p.tick*DT)
            frames.append(session.snapshot())
            frames[-1]['force'] = observe(p)[0]
    assert math.isclose(frames[-1]['energy']['batteryJ'],row['energy']['batteryJ'])
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(dict(frames=frames,domain={},success=row['success']),
                              allow_nan=False,default=lambda v:v.item()))


def compact(row):
    data = {k:row[k] for k in ('challenge','pace','success','seconds','error','pitch','landing')}
    if row['engine']=='native':
        audit_data = audit(row)
        data.update({k:audit_data[k] for k in ('bodyGapM','wheelGapM','flightS','peakPitchDeg')})
    return dict(data,**{k:row['energy'][k] for k in FIELDS})


def paired(task):
    site,engine,previous = task
    runs = [compact(r) for r in run(site,engine,previous)]
    assert len(runs)==24 and all(r['success'] and r['landing']['count']==1 for r in runs)
    summary = {k:mean(r[k] for r in runs) for k in (*FIELDS,'seconds')}
    summary.update(maxPitch=max(r['pitch'] for r in runs),
                   maxLanding=max(r['landing']['tiltDeg'] for r in runs),
                   maxSettleS=max(r['landing']['settleS'] for r in runs))
    if engine=='native':
        summary.update(minGap=min(r['bodyGapM'] for r in runs),minAir=min(r['flightS'] for r in runs))
    print(engine,previous,summary,flush=True)
    return dict(summary=summary,rows=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--film',type=Path)
    parser.add_argument('--out',type=Path,default=RESULT/'paired.json')
    parser.add_argument('--film-only',action='store_true')
    args = parser.parse_args()
    result = {}
    if args.film:
        for name,row in zip(('old','new'),run(args.site,'native',False,'power')):
            film(row,args.film/('jump_'+name+'.json'))
            print(name,compact(row),flush=True)
    if args.film_only:
        return
    engines = ('native','wasm')
    tasks = [(args.site,e,prev) for prev in (False,True) for e in engines]
    with ThreadPoolExecutor(3) as executor:
        for (_,e,prev),v in zip(tasks,executor.map(paired,tasks)):
            result.setdefault(e,{})['previous' if prev else 'current'] = v
    for e in engines:
        before,after = (result[e][name]['rows'] for name in ('previous','current'))
        for a,b in zip(before,after):
            assert a['pace']==b['pace'] and a['challenge']==b['challenge']
        result[e]['lowerCount'] = {k:sum(b[k]<a[k] for a,b in zip(before,after)) for k in FIELDS}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
