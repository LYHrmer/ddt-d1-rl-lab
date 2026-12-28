"""Train-only data collection. The previous driver labels force from the contact solver."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from .sense_bus import Bus,features
from .sense_cases import cases, prior_signatures, save
from .chain_samples import Session, apply_domain, road, advance, SPEC
from .traction_policy import observe
from .drive_server import OFFROAD


def schedule():
    for stage in ('hard','near','train','calibration'):
        for c in cases(stage):
            yield c,'stairs_80',0.,stage
    for i,route in enumerate(sorted(OFFROAD)):
        yield None,route,.50+.025*(i%8),'offroad'
    for route in ('stairs_50','stairs_60','stairs_70','stairs_80','uneven','mixed_60'):
        for v in (.473,.588,.714):
            yield None,route,v,'other'


def collect(job):
    c,route,v,stage=job
    s=Session(route,stair_policy='delta')
    bus=Bus()
    record=s.sensors.record
    def log(p,act):
        record(p,act)
        bus.record(p)
    s.sensors.record=log
    if c is not None:
        apply_domain(s.p,c['domain'])
        surface=road(c['domain'])
    rows=[]
    for i in range(SPEC['ticks'] if c else 620):
        if c is not None:
            advance(s,c,i,surface)
        else:
            s.command(dict(speed=v),i*.02)
            s.step(i*.02)
        if s.terminal:
            break
        x=features(bus.read(s.p))
        force,hubs=observe(s.p)
        rows.append(np.concatenate((x,force,hubs)))
        if c and s.p.d.qpos[0]>=SPEC['goal']:
            break
    return dict(name=c['name'] if c else route+'-'+str(v),stage=stage,count=len(rows)),np.array(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    sig=prior_signatures()
    a.work.mkdir(exist_ok=True,parents=True)
    rows=[]
    labels=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for i,(r,data) in enumerate(pool.map(collect,schedule()),1):
            labels.append(r)
            rows.append(data)
            if i%24==0:
                print(i,r['name'],sum(len(x) for x in rows),flush=True)
    if sig!=prior_signatures():
        raise ValueError('Stale teacher')
    data=np.concatenate(rows)
    np.save(a.work/'signals.npy',data)
    save(a.work/'signals.json',dict(weights=sig,episodes=labels))
    print(len(rows),data.shape,'complete')
