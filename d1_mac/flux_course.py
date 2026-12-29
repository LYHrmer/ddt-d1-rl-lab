"""Independent routes for phase control and causal motion tracking."""
import numpy as np
from .nav_world import _panel

SEED=dict(train=3417021,dev=4853910,test=8322057,stress=9301744)
SIZES=dict(train=96,dev=24,test=64,stress=32)


def courses(split):
    rng=np.random.default_rng(SEED[split])
    def u(a,b):
        return round(float(rng.uniform(a,b)),6)
    for i in range(SIZES[split]):
        k=i%4
        n=(3,4,1,3)[k]
        moving=k>=2
        hard=split=='stress' or (split in ('train','dev') and i%12>=8)
        spread=.09 if hard else .06
        x=u(3.48,4.22)
        speed=u(1.94,2.235) if not hard else (u(1.86,1.94) if (i//4)%2 else u(2.235,2.31))
        seq=[]
        motions=[]
        surfaces=[]
        impulses=[]
        for j in range(n):
            h=u(.060,.127) if not hard else u(.085,.129)
            if k==2:h=.11
            d=u(.03,.125) if not hard else u(.106,.165)
            if k==2:d=.04 if not hard else u(.065,.13)
            seq.append(dict(x=x,y=u(-.045,.045),w=u(1.35,1.88),block=0.,h=h,d=d))
            if moving:
                a=u(.075,.17) if not hard else u(.13,.205)
                motions.append([x,a,u(1.4,2.3) if not hard else u(1.65,2.65),u(0.,6.2831853)])
            if n>1 and (i+j)%3!=0:
                sign=rng.choice([-1.,1.])
                strength=u(.75,1.2) if not hard else u(1.20,1.50)
                impulses.append([round(x+u(-.14,.17),5),u(-60,60),u(-6,6)*strength,float(sign)*u(8,18)*strength])
            if (k==1 or k==3 and hard) and j<n-1:
                mid=x+u(1.91,2.06)
                z=u(.009,.026) if not hard else u(.026,.036)
                y=.21*(-1 if (i//4+j)%2 else 1)
                steps=[(-.24,0.),(-.052,z),(.052,z),(.24,0.)]
                parts=[_panel(mid+b,h0,mid+c,h1,y,.155) for (b,h0),(c,h1) in zip(steps,steps[1:])]
                surfaces.append(dict(kind='hump',x=mid,y=y,hx=.24,hy=.155,parts=parts))
            x=round(x+(u(3.37,4.42) if k==0 else u(4.19,4.9)),5)
        dom={a:u(1-spread,1+spread) for a in ('mass','inertia','damping')}
        dom['mu']=u(.63,1.14) if not hard else u(.49,.73)
        # Sparse deterministic frame loss for every arm, outside policy inputs.
        miss=[j for j in range(0,600,3) if rng.random() < (.045 if hard else .012)]
        yield dict(name='flux_'+split+str(i),sequence=seq,speed=speed,domain=dom,surfaces=surfaces,
                   impulses=impulses,motions=motions,miss=miss,group=('triple','rough','moving','chain')[k])
