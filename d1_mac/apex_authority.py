"""Post-hoc attribution, on the already scored 224 routes. No reselection."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from .apex_policy import Apex,choose
from .apex_eval import check,actor,read,save,describe,simulate
from .apex_trial import run
from .kite_review import outcomes
from .cedar_audit import reference
from .cedar_value import targets
from .kite_input import SCALE
from .axis_sensor import encoders
from .axis_motor import servo
from .step_env import SUBSTEPS,SERVO_STEPS

def group(speed):return 0 if speed<=1.94 else 2 if speed>=2.235 else 1

def fit():
    net=actor('apex')
    heads=[[np.array(x) for x in h] for h in net['heads']]
    # All 7 counterfactuals share a state. Use it once and do not read outcomes.
    x=np.array([r['state'][1] for r in read('branches') if r['state']])
    y=np.array([choose(net,heads,f) for f in x])
    bins=np.array([group(v) for v in x[:,0]])
    means=np.array([y[bins==k].mean(0) for k in range(3)])
    z=np.clip((x-net['center'])*net['scale'],-3.,3.)
    w=np.linalg.lstsq(np.column_stack([z,np.ones(len(z))]),y,rcond=None)[0]
    assert np.isfinite(w).all()
    save('surrogates',dict(n=len(x),counts=np.bincount(bins).tolist(),means=means.tolist(),linear=w.tolist(),
         lo=np.min(net['actions'],axis=0).tolist(),hi=np.max(net['actions'],axis=0).tolist()))

@lru_cache(None)
def models():return read('surrogates')

class Student(Apex):
    def decide(self,f):
        m=models()
        if self.arm=='speed_only':return m['means'][group(self.goal)]
        z=np.clip((np.array(f)-self.apex['center'])*self.apex['scale'],-3.,3.)
        raw=np.einsum('i,ij->j',np.r_[z,1.],m['linear'])
        return np.clip(raw,m['lo'],m['hi']).tolist()

class Transmission:
    """Remove the additive projection, keep intercept-conditioned GRU and lateral loop.
    Re-evaluate at the same delayed encoder packet, not with hypothetical physics.
    """
    def __init__(self,s,a):
        assert not a.apex['smooth']
        self.counts=np.zeros((6,16),np.int64)
        self.ticks=self.i=0
        self.queued=None
        update=a.update
        original=s.sensors.record
        def readout(t,x,z,out):self.raw=out[:6]
        a.record=readout
        def capture(*args):
            cmd=update(*args)
            self.new=None
            if a.stage=='gru':
                residual=(self.raw-np.asarray(a.effects[-1][2:]))*SCALE
                d,l,turn=cmd
                legs=l.copy()
                for k in range(2):legs[2*k:2*k+2,1:]+=residual[3*k:3*k+2]
                pre=np.zeros((4,4))
                pre[:,:3]=legs-l
                pre[:,3]=np.repeat(residual[2::3],2)
                self.new=(targets(cmd),targets((d+residual,legs,turn)),pre.ravel())
            return cmd
        a.update=capture
        def record(p,cmd):
            original(p,cmd)
            j=self.i%(SUBSTEPS*SERVO_STEPS)
            self.i+=1
            if j%SUBSTEPS:return
            if j==0:
                self.active=self.queued
                self.queued=self.new
                if self.queued is not None:
                    assert np.max(abs(self.queued[0].ravel()-p.io.last_clipped*p.scale))<1e-9
                if self.active is not None:
                    self.ticks+=1
                    x,y,delta=self.active
                    self.real=reference(x);self.other=reference(y)
                    self.effect=abs(x-y).ravel()
                    self.asked=abs(delta)>1e-6
                    self.peak=np.zeros(16)
                    self.counts[0]+=self.asked
                    self.counts[1]+=self.asked&(self.effect<=1e-6)
                    self.counts[2]+=self.asked&(self.effect>1e-6)&(self.effect<abs(delta)-1e-6)
            if self.active is None:return
            bus=encoders(p.d.sensordata)
            torque=servo(*self.real,bus,p.limits)
            assert np.max(abs(p.d.ctrl-torque))<1e-8
            self.peak=np.maximum(self.peak,abs(torque-servo(*self.other,bus,p.limits)))
            if j==(SERVO_STEPS-1)*SUBSTEPS:
                for k,threshold in enumerate((1e-6,.01*p.limits,.05*p.limits)):
                    self.counts[3+k]+=self.asked&(self.peak>=threshold)
        s.sensors.record=record

def measure(job):
    s,k=job
    if k!='apex':return run(s,actor('apex'),k,controller=Student),None
    meters=[]
    def hook(world,a,first):
        if first:meters.append(Transmission(world,a))
    r=simulate(s,k,hook)
    return r,dict(ticks=meters[0].ticks,counts=meters[0].counts.tolist())

def main():
    check()
    fit()
    saved=read('test')['rows']+read('stress')['rows']
    arms=('apex','speed_only','linear')
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        it=iter(pool.map(measure,[(r['scene'],k) for r in saved for k in arms]))
        for i,old in enumerate(saved):
            row=dict(name=old['scene']['name'],runs={})
            for k in arms:
                r,audit=next(it)
                if k=='apex':
                    assert json.loads(json.dumps(r,default=lambda x:x.item()))==old['runs']['apex']
                    row['audit']=audit
                row['runs'][k]=r
            rows.append(row)
            if (i+1)%32==0:print(i+1,flush=True)
    check()
    groups={'all':rows,'low':[],'high':[],'standard':rows[:96]}
    for old,row in zip(saved[96:],rows[96:]):
        groups['low' if old['scene']['speed']<=1.94 else 'high'].append(row)
    stats={}
    for k,v in groups.items():
        m=np.sum([r['audit']['counts'] for r in v],axis=0)
        stats[k]=dict(arms=describe(v),outcomes={j:outcomes(v,j) for j in arms},
            ticks=sum(r['audit']['ticks'] for r in v),
            byChannel={n:m[:,ids].sum(1).tolist() for n,ids in
                [('rearThigh',[9,13]),('rearKnee',[10,14]),('wheels',[3,7,11,15])]})
    save('authority',dict(rows=rows,stats=stats))
    print('authority',stats['all']['byChannel'],flush=True)

if __name__=='__main__':main()
