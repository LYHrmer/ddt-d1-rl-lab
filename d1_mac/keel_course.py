"""Disjoint streams with drift, intermittent vision and withheld motion families."""
import numpy as np
from .nav_world import _panel

SEEDS=dict(train=15209871,dev=24825417,test=38579211,stress=42156379,brake=59382733,stopdev=61879231)
COUNTS=dict(train=96,dev=24,test=64,stress=48,brake=48,stopdev=16)


def courses(split):
    rng=np.random.default_rng(SEEDS[split])
    def u(a,b):return round(float(rng.uniform(a,b)),6)
    for i in range(COUNTS[split]):
        k=i%4
        stress=split=='stress'
        braking=split in ('brake','stopdev')
        hard=stress or braking or (split in ('dev','train') and i%12>=6)
        n=(3,4,1,3)[k] if not braking else 1
        moving=stress or k>1 or (braking and i%6!=0) or (hard and not braking) or (not braking and i%8<2)
        seq,surfaces,motions,impulses=[],[],[],[]
        speed=u(1.94,2.235) if not hard else (u(1.86,1.94) if i//4%2 else u(2.235,2.31))
        x=u(3.48,4.22)
        for j in range(n):
            h=u(.085,.129) if hard else u(.06,.127)
            d=u(.106,.165) if hard else u(.03,.125)
            if k==2:h=.11
            if braking:
                if k%2:h=u(.15,.21)
                else:d=u(.212,.265)
            seq.append(dict(x=x,y=u(-.045,.045),w=u(1.35,1.88),block=0.,h=h,d=d))
            if moving:
                amp=u(.13,.205) if hard else u(.075,.17)
                if stress or (split=='brake' and i%4 in (0,1)):
                    # Smooth reversal with changing tempo or a skewed pulse.
                    law='chirp' if i//4%2==0 else 'pulse'
                    motions.append([x,amp,u(1.75,2.7),round(x/speed+u(-.55,.85),6),u(.7,1.65),law])
                elif hard and i%3 and not braking:
                    motions.append([x,amp,u(1.65,2.65),round(x/speed+u(-.55,.85),6),u(.65,1.55)])
                else:
                    motions.append([x,amp,u(1.65,2.65) if hard else u(1.4,2.3),u(0.,6.2831853)])
            if n>1 and (i+j)%3!=0:
                strength=u(1.2,1.5) if hard else u(.75,1.2)
                impulses.append([round(x+u(-.14,.17),5),u(-60,60),u(-6,6)*strength,
                                 float(rng.choice([-1,1]))*u(8,18)*strength])
            if (k==1 or k==3 and hard) and j<n-1:
                mid=x+u(1.91,2.06)
                z=u(.026,.036) if hard else u(.009,.026)
                y=.21*(-1 if (i//4+j)%2 else 1)
                steps=[(-.24,0.),(-.052,z),(.052,z),(.24,0.)]
                parts=[_panel(mid+b,h0,mid+c,h1,y,.155) for (b,h0),(c,h1) in zip(steps,steps[1:])]
                surfaces.append(dict(kind='hump',x=mid,y=y,hx=.24,hy=.155,parts=parts))
            x=round(x+(u(3.37,4.42) if k==0 else u(4.19,4.9)),5)
        spread=.09 if hard else .06
        dom={a:u(1-spread,1+spread) for a in ('mass','inertia','damping')}
        dom['mu']=u(.49,.73) if hard else u(.63,1.14)
        miss=[j for j in range(0,600,3) if rng.random()<(.045 if hard else .012)]
        group=('triple','rough','single','chain')[k] if not braking else ('wide','high','movingWide','movingHigh')[2*int(moving)+k%2]
        bias=[u(-a,a) for a in [.01]*3+[.001]*3]
        drift=[u(-a,a) for a in [.010]*3+[.001]*3]
        noise=int(rng.integers(1,2**31))
        yield dict(name='keel_'+split+str(i),sequence=seq,speed=speed,domain=dom,surfaces=surfaces,
                   impulses=impulses,motions=motions,miss=miss,group=group,noise=noise,bias=bias,drift=drift)
