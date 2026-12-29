"""Consecutive hold scoring for one or two transverse barriers."""
from copy import deepcopy
import numpy as np
import mujoco as mj
from .axis_trial import control


def sustain(s,a,result):
    b=result['brake']
    if not b or not b['safe']:return dict(held=False,state='unsafe')
    assert a.braking==100 and a.veto
    p=s.p
    m,d=p.m,p.d
    bars=[m.geom('barrier_'+str(j)).id for j in range(len(s.boxes))]
    bar=bars[-1]
    parts=[i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]]==p.b and
           (m.geom_contype[i]&m.geom_conaffinity[bar] or m.geom_conaffinity[i]&m.geom_contype[bar])]
    assert set(p.w)<=set(parts)
    original=s.sensors.record
    gap=b['margin']
    rest=True
    def sample(plant,cmd):
        nonlocal gap,rest
        original(plant,cmd)
        gap=min(gap,min(float(mj.mj_geomDistance(m,d,i,k,5.,None)) for i in parts for k in bars))
        rest=rest and bool(np.linalg.norm(d.qvel[:3])<.05 and np.linalg.norm(d.qvel[3:6])<.15
                           and d.xmat[p.b,8]>.99 and d.ncon>0 and np.max(abs(d.qvel[9:22:4]))<1.)
    s.sensors.record=sample
    x=float(d.qpos[0])
    state='held'
    for i in range(200):
        fallen=s.advance(*control(a,s.est,None))
        if s.sensors.collision:state='collision';break
        if fallen:state='fallen';break
        if not rest:state='moved'
    return dict(held=state=='held' and gap>0.,seconds=a.braking*.02,state=state,
                minGap=gap,extraTravel=float(d.qpos[0])-x)


def first_ok(scene,r):
    l=r['rails'][0]
    edge=scene['sequence'][0]['x']+(scene['motions'][0][1] if scene['motions'] else 0)
    return bool(l.get('over') and l['airAtCentre'] and l['air']>100 and l['gap']>0.
                and l['speed']>=1.8 and r['end']['x']>edge+1.05 and r['brake']
                and r['brake']['x']>edge and not r['contacts'])


def stopped(row,arm,pair):
    r=row['runs'][arm]
    hold=row['holds'][arm]
    if not (r['brake'] and r['brake']['safe'] and hold['held']):return False
    scene=row['scene']
    edge=scene['sequence'][-1]['x']-(scene['motions'][-1][1] if scene['motions'] else 0.)
    if r['end']['x']+max(0.,hold['extraTravel'])>=edge:return False
    return not pair or first_ok(scene,r)
