"""Single-session jump, avoidance and four stairs. The only command is speed."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse
from .drive_server import Session
from .fusion_world import course,HOLDOUT
from .fusion_audit import _Trace
from .grip_sense import signatures,ROOT
from .step_env import DT
from .select_phase import save


def trial(job):
    seed,speed,policy=job
    s=Session('fusion_80',world=course(seed,rise=.08,hurdle=.11),stair_policy=policy)
    observer=_Trace(s,False)
    s.sensors.record=observer.record
    flying=0
    for tick in range(2500):
        s.command(dict(speed=speed),tick*DT)
        s.step(tick*DT)
        if s.crossing and s.crossing.skill=='jump' and s.crossing.frame is not None:
            flying+=int(s.p.d.ncon==0)
        if s.terminal:
            break
    n=sum(min(e.peak_command_air)>=20 and None not in e.cross_ms for e in observer.stairs)
    options=dict(s.sense.counts) if s.sense else {}
    finish=s.terminal=='finish' and min(s.p.d.geom_xpos[s.p.w,0])>s.world.edges[-1][0]
    return dict(layout=seed,speed=speed,policy=policy,terminal=s.terminal or 'timeout',
                x=float(s.p.d.qpos[0]),t=(tick+1)*DT,options=options,flight_ms=flying*20,
                completed=bool(finish),active_steps=n,active4=bool(finish and n==4))


def run(workers):
    sig=signatures()
    jobs=[(seed,v,k) for seed in HOLDOUT for v in (.60,.70,.80) for k in ('delta','sense')]
    with ProcessPoolExecutor(workers) as pool:
        data=list(pool.map(trial,jobs))
    if sig!=signatures():
        raise ValueError('Changed policy')
    for k in ('delta','sense'):
        for v in (.60,.70,.80):
            rows=[r for r in data if r['speed']==v and r['policy']==k]
            print(k,v,Counter(r['terminal'] for r in rows),sum(r['active4'] for r in rows),
                  sum(r['flight_ms']>0 for r in rows),flush=True)
    save(ROOT/'circuit.json',dict(weights=sig,rows=data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args().workers)
