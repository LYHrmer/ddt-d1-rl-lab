"""Auxiliary experiment on delayed cruise speed error, before the veto boundary."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import sys
from .echo_policy import Echo
from .echo_data import read,save,ROOT
from .echo_dev import courses,run,stopped,sustain,deepcopy

def fit():
    from .echo_world import load,torch,nn
    torch.set_num_threads(1)
    torch.manual_seed(47418)
    def pairs(split):
        seq,_=load(split)
        pairs=[]
        for a in seq:
            # All labels are future wheel/IMU odometry. Ignore any interval
            # in which control has already moved to braking or jumping.
            cruise=(a[:,22]==0)&(a[:,65]==0)&(a[:,67]==0)
            live=np.lib.stride_tricks.sliding_window_view(cruise,9).all(1)&(a[:-8,31]<1.6)
            ids=np.flatnonzero(live)
            pairs.append(np.column_stack([a[ids,:38],a[ids+8,1]]))
        r=torch.tensor(np.concatenate(pairs))
        return r[:,:38],r[:,38]
    x,y=pairs('train')
    v,t=pairs('validate')
    net=nn.Sequential(nn.Linear(38,24),nn.Tanh(),nn.Linear(24,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(18):
        for j in torch.randperm(len(x)).split(256):
            pred=net(x[j]).flatten()
            loss=((pred-y[j]).square()*(1.+2.*y[j].abs())).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        f=net(v).flatten()
        info=dict(train=len(x),validation=len(v),rms=float(((f-t)/5).square().mean().sqrt()),
                  persistence=float(((v[:,1]-t)/5).square().mean().sqrt()),zero=float((t/5).square().mean().sqrt()))
        print(info,flush=True)
        save('approach',dict(**info,layers=[p.tolist() for p in net.parameters()]))

class Approach(Echo):
    def __init__(self,net,goal,mode):
        super().__init__(net,goal,mode)
        self.approach=list(map(np.asarray,net['nova']['approach']))
    def decide(self,x,v,yaw,up):
        super().decide(x,v,yaw,up)
        if self.reason or self.start is not None or x[31]>=1.6:return
        w,b,y,c=self.approach
        speed=float((y@np.tanh(w@x[:38]+b)+c)[0])/5.
        # Retain the forecast brake and all safety stops. A half correction
        # fits within the existing range of anticipatory wheel trim.
        self.reduce=float(np.clip(self.reduce-6.895*speed/1.35,0,1))

@lru_cache(None)
def weights():return dict(read('final'),approach=read('approach')['layers'])

def trial(job):
    s,part=job
    hold=[]
    def capture(world,a,first):
        if first:hold.extend([world,a])
    r=run(s,weights(),'echo',capture,True,Approach)
    stop=part=='stop_dev'
    h=sustain(*hold,deepcopy(r)) if stop else {}
    ok=stopped(dict(scene=s,runs={'a':r},holds={'a':h}),'a',len(s['sequence'])>1) if stop else r['fast']
    harm=r['state'] in ('collision','fallen','unstopped') or h.get('state') in ('moved','collision','fallen')
    return dict(name=s['name'],part=part,ok=bool(ok),hazard=bool(harm),energy=r['end']['joules'],
                state=r['state'],reason=r['reason'],hits=r['contacts'],hold=h)

def test():
    with ProcessPoolExecutor(6) as pool:
        data=list(pool.map(trial,[(s,k) for k in ('dev','inspect','stop_dev') for s in courses(k)]))
    before=read('dev')[read('selection')['pick']]
    def metrics(d):
        return [sum(r['ok'] for r in d if r['part']==part) for part in ('dev','inspect','stop_dev')]+[sum(r['hazard'] for r in d)]
    a,b=metrics(before),metrics(data)
    # Require each dev group to hold, strictly more completed routes,
    # fewer hazards and lower energy. This cannot change the chosen GRU.
    diff=float(np.mean([r['energy']-p['energy'] for r,p in zip(data,before) if r['ok'] and p['ok'] and r['part']!='stop_dev']))
    keep=all(x>=y for x,y in zip(b[:3],a[:3])) and sum(b[:2])>sum(a[:2]) and b[3]<a[3] and diff<0
    save('approach_dev',dict(before=a,after=b,keep=keep,energy=diff,rows=data))
    print(a,b,keep,diff,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    if 'fit' in sys.argv:fit()
    if 'dev' in sys.argv:test()
