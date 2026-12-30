"""Collect interventions on the OEM plant. Only packet histories and outputs are model inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,time
import numpy as np
from .echo_data import save,read,ROOT
from .echo_course import courses
from .echo_action import Interface
from .nova_trial import run
from .nova_eval import actor

CACHE=Path(os.environ.get('W','.mac-cache/echo'))
SEED=921403633

from .echo_policy import Echo

class Explore(Interface):
    def policy(self,x):
        if self.ended:return np.zeros(9)
        # Sensor-conditioned excitation. Sign-paired on the same trajectory prefix.
        z=[1.,x[0],x[2],x[3],x[6],x[7],x[9],x[11],x[13],x[18],x[21],*x[-6:]]
        return np.tanh(self.coeff@z+self.pulses[self.tick%len(self.pulses)])

    def finished(self):
        if self.first_only:self.ended=True

class Revisit(Echo):
    """Refresh the replay distribution around a trained pilot."""
    def policy(self,x):
        center=super().policy(x)
        noise=Explore.policy(self,x)
        self.noise=noise
        return np.clip(center+noise,-1.,1.)

    def finished(self):
        self.ended=True


def reward(r,j):
    l=r['rails'][j]
    cleared=bool(l.get('over') and l['airAtCentre'] and l['air']>100 and l['gap']>0 and
        l['speed']>=1.8 and not any(k==j for k,_ in r['contacts']))
    touched=any(k==j for k,_ in r['contacts'])
    launched=j<len(r['actions'])
    # No credit for the gap to a rail that was never reached.
    f,b,c,d=r['bodyMin'][j]
    gaps=[min(.09,z) for z in [f,b,c,d]] if cleared else [0.]*4
    return [float(cleared),float(touched),float(launched),*gaps]

def rollout(job):
    scene,seed,sign,part=job
    rng=np.random.default_rng(seed)
    gain=rng.uniform(.25,.90)
    w=rng.standard_normal((9,17))*.16
    w[:,0]=rng.standard_normal(9)*.55
    pulses=rng.standard_normal((650,9))
    pulses=np.repeat(pulses,rng.integers(2,9),axis=0)*.175
    # Sparse single-channel, axle-specific and dense excitation.
    mask=np.ones(9)
    if seed%5==0:mask=(np.arange(9)==(seed//5)%9).astype(float)
    if seed%5==1:mask[2:5]=0.
    if seed%5==2:mask[5:8]=0.
    mask*=gain*sign
    first=part in ('identify','validate','roll')
    samples=[]
    def capture(s,a,init):
        if init:
            a.coeff=mask[:,None]*w
            a.pulses=pulses*mask
            a.first_only=first
            a.ended=False
            return
        # Called after physical execution. Energy is only a reward label.
        active=a.prior is not None
        prev=a.prior if active else np.zeros(6)
        excitation=a.noise if part=="roll" else a.residual
        samples.append([*a.raw,*prev,*excitation,*a.last,float(active),
            float(a.start==a.tick),float(a.reason is not None),s.sensors.energy.snapshot()['batteryJ']])
    model=actor('nova')
    if part=='roll':model=dict(model,echo=read('pilot12'))
    r=run(scene,model,'echo',capture,True,Revisit if part=='roll' else Explore)
    mat=np.array(samples,dtype=np.float32)
    labels=[reward(r,j) for j in range(len(r['rails']))]
    info=dict(name=scene['name'],sign=sign,seed=seed,speed=scene['speed'],n=len(labels),
        state=r['state'],reason=r['reason'],hits=r['contacts'],ok=r['fast'],rails=labels,
        energy=r['end']['joules'],peak=r['peak'],recovery=r['recovery'],ticks=len(mat),
        durations=[e.get('duration') for e in r['actions']])
    return info,mat

def collect(split,pool):
    if split not in ('identify','train','validate','roll'):raise ValueError(split)
    if split=='roll':
        samples=list(courses('probe'))
        for s in courses('route'):
            if len(s['sequence'])<2:continue
            s['sequence']=s['sequence'][:2]
            s['motions']=s['motions'][:2]
            s['impulses']=[q for q in s['impulses'] if q[0]<s['sequence'][1]['x']+.5]
            s['surfaces']=[q for q in s['surfaces'] if q['x']<s['sequence'][1]['x']]
            samples.append(s)
    else:samples=list(courses(split))
    jobs=[(s,SEED+100000*['identify','train','validate','roll'].index(split)+i,sign,split)
          for i,s in enumerate(samples) for sign in (1,-1)]
    meta=[];data=[]
    now=time.monotonic()
    for info,x in pool.map(rollout,jobs):
        meta.append(info)
        data.append(x)
        if len(data)%2==0:
            j=min(len(data[-1]),len(data[-2]))
            # No perturbation reaches the plant before a verified approach.
            np.testing.assert_array_equal(data[-2][:min(30,j),:44],data[-1][:min(30,j),:44])
        if len(data)%32==0:print(split,len(data),sum(r['ok'] for r in meta),round(time.monotonic()-now,1),flush=True)
    np.savez_compressed(CACHE/(split+'.npz'),*data)
    save('collect_'+split,meta)
    print('saved',split,len(meta),sum(map(len,data)),flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(int(os.environ.get('D1_ECHO_WORKERS','7'))) as pool:
        for k in sys.argv[1:]:collect(k,pool)
