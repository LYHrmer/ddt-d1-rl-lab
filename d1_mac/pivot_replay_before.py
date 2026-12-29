"""Blind native reconstruction of Lever failures for diagnostic replay only.

This uses the previous round exclusively. The simulator-free controller does
not import this module. Measurement callbacks only read, never supply, the
truth positions, velocities or contacts. At 50 Hz we record measurements
already available to the driver and at 500 Hz audit first contact.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math

import numpy as np

from .axis_replay import DT
from .prism_replay import PHYSICS
from .p0_replay import compact
from .span_review import missed,type_of
from .lever_eval import read,check,simulate


def old_cases(rows):
    selected={}
    for row in rows:
        z=row['runs']['lever']
        if z['fast']:continue
        parts=[part for _,part in z['contacts']]
        selected[row['scene']['name']]=dict(
            missed=missed(z),state=type_of(z),stop=z['state']=='veto',fall=z['state']=='fallen',
            reason=z['reason'],rear=any(p in ('RL_foot','RR_foot') for p in parts),
            front=any(p in ('FL_foot','FR_foot') for p in parts),
            calf=any(p.endswith('_calf') for p in parts),
            noStop=row['runs']['no_stop']['state'],noStopFast=row['runs']['no_stop']['fast'],
            parts=parts,alsoPassed=[k for k,v in row['runs'].items() if v['fast']])
    assert len(selected)==53
    assert [sum(bool(z[k]) for z in selected.values()) for k in ('missed','fall','stop','front','rear','calf')]==[7,12,15,10,12,4]
    return selected


def diagnose(job):
    scene,z,prior=job
    hits,centres,previous=[],{},{}
    step=0
    boundary=[]
    ticks=[]
    peaks=[]
    triggers=[]

    def record(rig,actor,first):
        if not first:return
        p=rig.p
        m,d=p.m,p.d
        bars=[m.geom('barrier_'+str(i)).id for i in range(len(scene['sequence']))]
        original=rig.sensors.record
        velocity=d.qvel[:3].copy()
        update=actor.update
        horizon=actor.horizon

        def log_horizon(v):
            h=horizon(v)
            triggers.append((actor.tick,max(1.08,v*h+.008*actor.g[2])))
            return h

        def log_update(view,pos,v,rot,gyro,q,rate):
            t=actor.tick+1
            start=actor.start
            f=actor.phase
            out=update(view,pos,v,rot,gyro,q,rate)
            if actor.braking<=1:
                dx=actor.motion(0)-pos if actor.track else None
                limit=triggers[-1][1] if triggers and triggers[-1][0]==t else None
                ticks.append(dict(tick=t,t=round((t-1)*DT,3),phase=round(float(f),4),stage=actor.stage,
                    speed=round(float(v),5),error=round(float(v-actor.goal),5),
                    pitch=round(math.asin(-rot[6]),5),roll=round(math.atan2(rot[7],rot[8]),5),
                    yaw=round(math.atan2(rot[3],rot[0]),5),gyro=np.round(gyro,4).tolist(),
                    seen=len(actor.seen),preview=len(actor.preview),bank=len(actor.bank),
                    verified=bool(actor.verified),launch=actor.start==t,release=start is not None and actor.start is None,
                    reason=actor.reason,distance=None if view is None else round(float(view['distance']),4),
                    valid=None if view is None else view['landing']=='clear',
                    expected=None if dx is None else round(float(dx),5),
                    trigger=None if limit is None else round(float(limit),5)))
            return out

        def sample():
            nonlocal step
            for i,k in enumerate(bars):
                if d.xpos[p.b,0]>=d.geom_xpos[k,0]:
                    centres.setdefault(i,step)
            a=d.xmat[p.b]
            tilt=float(math.acos(min(1.,max(-1.,a[8]))))
            if not peaks or tilt>peaks[-1]['radians']:
                peaks[:]=[dict(radians=tilt,t=step*PHYSICS,stage=actor.stage,roll=math.atan2(a[7],a[8]),
                                pitch=math.asin(-a[6]),velocity=velocity.tolist(),launches=len(actor.events))]
            if not hits:
                for j,(l,h) in enumerate(d.contact.geom):
                    if l not in bars and h not in bars:continue
                    k,link=(l,h) if l in bars else (h,l)
                    index=bars.index(k)
                    x=d.geom_xpos[k,0]
                    front,back=x-m.geom_size[k,0],x+m.geom_size[k,0]
                    top=d.geom_xpos[k,2]+m.geom_size[k,2]
                    point=d.contact[j].pos
                    hits.append(dict(step=step,centre=centres.get(index),part=m.body(m.geom_bodyid[link]).name,
                        bar=index,t=step*PHYSICS,nearMm=float((point[0]-front)*1e3),
                        farMm=float((back-point[0])*1e3),topMm=float((top-point[2])*1e3),
                        vel=float(velocity[0]),vz=float(velocity[2]),pitch=math.degrees(math.asin(-a[6])),
                        gapMm=float(d.contact[j].dist*1000),phase=actor.axles.tolist(),stage=actor.stage,
                        offset=float(d.geom_xpos[link,0]-x),clear=float(d.geom_xpos[link,2]-top),
                        barrierVelocity=float((x-previous[k])/PHYSICS)))
                    break
            for k in bars:previous[k]=float(d.geom_xpos[k,0])
            velocity[:]=d.qvel[:3]
            step+=1

        def probe(plant,cmd):
            original(plant,cmd)
            sample()

        rig.sensors.record=probe
        actor.update=log_update
        actor.horizon=log_horizon
        boundary.append(sample)

    actual=simulate(scene,'lever',record)
    if json.loads(compact(actual))!=z:
        raise ValueError('Lever trace drift '+scene['name'])
    boundary[0]()
    hit=hits[0] if hits else None
    if bool(hit)!=bool(z['contacts']) or (hit and [hit['bar'],hit['part']] not in z['contacts']):
        raise ValueError('Missing contact '+scene['name'])
    loads=[dict(tick=e['tick'],index=e['index'],selected=e['pred'][e['index']],base=e['pred'][0])
           for e in z['effects'] if e['stage']=='load']
    # Save the final pre-veto history, plus release times and the current pose.
    releases=[g['t'] for g in ticks if g['release']]
    item=dict(name=scene['name'],**prior,hit=hit,peak=peaks[0],launches=len(z['actions']),
              loads=loads,releases=releases,brake=z['brake'],terminal=z['end'],
              recent=ticks[-(65 if prior['missed'] else 12):])
    return item


def before():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    cases=old_cases(rows)
    jobs=[(r['scene'],r['runs']['lever'],cases[r['scene']['name']]) for r in rows if r['scene']['name'] in cases]
    with ProcessPoolExecutor(2) as pool:
        data=[]
        for item in pool.map(diagnose,jobs):
            data.append(item)
            if item['missed'] or len(data)%8==0:print(len(data),item['name'],item['state'],item['reason'],flush=True)
    check()
    target=Path(__file__).parent/'results/pivot/before.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    text=compact(data)+'\n'
    if target.exists():
        assert target.read_text()==text
    else:target.write_text(text)
    print('Reproduced',len(data),'archived Lever routes.',Counter(v['state'] for v in data))


if __name__=='__main__':before()
