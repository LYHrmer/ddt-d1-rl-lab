"""Measure control authority before training. No archival routes."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import time,math
import numpy as np
from .lever_eval import simulate
from .pivot_data import ROOT,save
from .pivot_course import courses
from .flux_policy import clip

# Preload, air trim, front / rear flexion, pitch damping, speed restoration.
PILOTS=[(0,0,0,0,0,0),(0,-14,0,0,0,0),(.85,-12,-.055,-.08,0,0),
        (0,-10,-.09,-.14,0,0),(0,0,0,0,1,0),(0,0,0,0,-1,0),
        (0,0,0,0,0,1),(.45,-12,-.055,-.08,1,1)]


def explore(scene):
    seq=[]
    for lead,trim,kf,kr,damp,reg in PILOTS:
        def wrap(s,a,first):
            if not first:return
            observe,update=a.observe,a.update
            def listen(*args):
                observe(*args)
                if a.start is not None and a.tick-a.start>=8 and a.phase<13:
                    a.preload+=lead/.22
            a.observe=listen
            def pulse(view,pos,v,r,g,q,dq):
                u,legs,steer=update(view,pos,v,r,g,q,dq)
                if a.veto:return u,legs,steer
                f=a.phase
                if 20<=f<36:
                    b=min(1.,(f-20)/4.,(36-f)/3.)
                    legs[:2,2]+=kf*b;legs[2:,2]+=kr*b
                    if f<31:u[2::3]+=trim*b
                if f>=30:
                    p=clip(-r[6]*5+.24*g[1])
                    k=min(1.,(f-30.)/4.)*p*damp
                    legs[:2,2]+=.16*k;legs[2:,2]-=.16*k
                    legs[:,1]-=.09*k
                    u[2::3]+=3*k
                if a.events and (f>=37 or f<0):
                    u[2::3]+=reg*clip(14*(a.goal-v),1.8)
                    steer+=reg*clip(-7*math.atan2(r[3],r[0])-.48*g[2],1.2)
                    steer=clip(steer,4.)
                return u,legs,steer
            a.update=pulse
        r=simulate(scene,'span',wrap)
        seq.append(dict(fast=r['fast'],state=r['state'],peak=r['peak'],contacts=r['contacts'],
                        reason=r['reason'],J=r['end']['joules'],gaps=r['bodyMin'],n=len(r['actions'])))
    return dict(name=scene['name'],runs=seq)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    t=time.time()
    with ProcessPoolExecutor(7) as pool:
        rows=[]
        for r in pool.map(explore,courses('pilot')):
            rows.append(r)
            if not len(rows)%8:print(len(rows),round(time.time()-t),flush=True)
    save('pilot',dict(actions=PILOTS,rows=rows))
    for i,g in enumerate(zip(*(r['runs'] for r in rows))):
        print(i,Counter(r['state'] for r in g),Counter(r['contacts'][0][1][0] for r in g if r['contacts']),
              np.mean([v['J']-r['runs'][0]['J'] for v,r in zip(g,rows) if v['fast'] and r['runs'][0]['fast']]))
