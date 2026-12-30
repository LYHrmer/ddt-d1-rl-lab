"""Training-only exploration of wheel damping and joint target smoothing."""
from concurrent.futures import ProcessPoolExecutor
from .apex_course import practice
from .apex_policy import Apex
from .apex_trial import run
from .apex_collect import parent,ACTIONS
from .apex_data import save,ROOT

def attenuate(u,last,style):
    if style==0:return u
    u=u.copy()
    if style in (1,2,4):
        for j in (2,5):
            u[j]-=(.45 if style==1 else .8)*min(0.,u[j]+.12)
    if last is not None and style in (3,4):
        # Only remove high frequency residual motion (keep plant clamps).
        u+=.16*(last-u)
    return u

class Damping(Apex):
    def motor(self,x):
        if self.tick==self.start:self.last=None
        u=super().motor(x)
        if u is None:return u
        self.last=attenuate(u,self.last,self.apex['style'])
        return self.last

def explore(job):
    s,i=job
    r=run(s,dict(base=parent(),force=ACTIONS[1],style=i),'explore',controller=Damping)
    return dict(scene=s['name'],arm=i,fast=r['fast'],state=r['state'],joules=r['end']['joules'],hit=r['contacts'])

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(2) as pool:
        jobs=[(s,i) for s in list(practice('route'))[:32] for i in range(5)]
        z=list(pool.map(explore,jobs))
        save('energy_train',z)
        for i in range(5):
            paired=[r['joules']-p['joules'] for r,p in zip(z[i::5],z[::5]) if r['fast'] and p['fast']]
            print(i,sum(g['fast'] for g in z[i::5]),len(paired),sum(paired)/max(1,len(paired)))
