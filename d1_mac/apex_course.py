"""Independent streams. Ordinary and pressure tests keep the Span generator unchanged."""
import numpy as np
from .nav_world import _panel

SEEDS=dict(identify=148917443,validate=279501649,train=381369053,dev=492826937,
           test=582933311,stress=693451221,brake=726497113,pair_stop=819193387,probe=919136147,
           inspect=1017463521,stop_train=1149007829,stop_dev=1297534681,route=1391894721)
SEEDS={k:v+5831258531 for k,v in SEEDS.items()}
COUNTS=dict(identify=64,validate=24,train=384,dev=64,test=96,stress=128,brake=48,pair_stop=48,probe=96,
            inspect=24,stop_train=160,stop_dev=32,route=256)


def courses(split):
    rng=np.random.default_rng(SEEDS[split])
    def u(a,b):return round(float(rng.uniform(a,b)),6)
    for i in range(COUNTS[split]):
        k=i%4
        stress=split=='stress'
        stop=split in ('stop_train','stop_dev')
        braking=split=='brake' or (stop and i%4<2)
        paired=split in ('probe','pair_stop','identify','validate','inspect') or (stop and not braking)
        single=paired
        learn=single or split in ('train','route','dev')
        hard=stress or braking or (learn and (i%12>=4 or single and i%12>=1))
        if split=="inspect":hard=True
        # Draw the six hard factors independently in training and validation.
        wide,slip,high,ridge,disturb,drop=(rng.random(6)<.78 if hard and learn else [hard]*6)
        if split=="inspect" or (split=="train" and i%5 in (0,1)):hard=wide=high=slip=ridge=disturb=drop=True
        n=2 if paired else 1 if braking else (3,4,1,3)[k]
        moving=stress or k>1 or (braking and i%6!=0) or (hard and not braking) or (not braking and i%8<2)
        seq,surfaces,motions,impulses=[],[],[],[]
        speed=u(1.94,2.235) if not hard else (u(1.86,1.94) if (i//8%2 if stress else rng.random()<.5) else u(2.235,2.31))
        if split=="train" and i%5 in (0,1):speed=u(1.86,1.96)
        x=u(3.48,4.22)
        for j in range(n):
            h=u(.085,.129) if high else u(.06,.127)
            d=u(.106,.165) if wide else u(.03,.125)
            if k==2 and not single:h=.11
            if braking or ((split=='pair_stop' or stop) and j==1):
                if i//8%2 if paired else k%2:h=u(.15,.21)
                else:d=u(.212,.265)
            seq.append(dict(x=x,y=u(-.045,.045),w=u(1.35,1.88),block=0.,h=h,d=d))
            if moving:
                amp=u(.13,.205) if hard else u(.075,.17)
                if stress or (braking and i%4 in (0,1)) or (learn and hard and rng.random()<.70):
                    # Smooth reversal with changing tempo or a skewed pulse.
                    law='chirp' if rng.random()<.5 else 'pulse'
                    # Two-frequency motion now also appears in training.
                    if (stress and i//4%2) or (learn and rng.random()<.67):law='beat'
                    motions.append([x,amp,u(1.75,2.7),round(x/speed+u(-.55,.85),6),u(.7,1.65),law])
                elif hard and i%3 and not braking:
                    motions.append([x,amp,u(1.65,2.65),round(x/speed+u(-.55,.85),6),u(.65,1.55)])
                else:
                    motions.append([x,amp,u(1.65,2.65) if hard else u(1.4,2.3),u(0.,6.2831853)])
            if (n>1 or single) and (i+j)%3!=0:
                strength=u(1.2,1.5) if disturb else u(.75,1.2)
                impulses.append([round(x+u(-.14,.17),5),u(-60,60),u(-6,6)*strength,
                                 float(rng.choice([-1,1]))*u(8,18)*strength])
            if (k==1 or k==3 and hard) and j<n-1:
                mid=x+u(1.91,2.06)
                z=u(.026,.036) if ridge else u(.009,.026)
                y=.21*(-1 if (i//4+j)%2 else 1)
                steps=[(-.24,0.),(-.052,z),(.052,z),(.24,0.)]
                parts=[_panel(mid+b,h0,mid+c,h1,y,.155) for (b,h0),(c,h1) in zip(steps,steps[1:])]
                surfaces.append(dict(kind='hump',x=mid,y=y,hx=.24,hy=.155,parts=parts))
            x=round(x+(u(3.37,4.42) if k==0 else u(4.19,4.9)),5)
        spread=.09 if hard else .06
        dom={a:u(1-spread,1+spread) for a in ('mass','inertia','damping')}
        dom['mu']=u(.49,.73) if slip else u(.63,1.14)
        miss=[j for j in range(0,600,3) if rng.random()<(.045 if drop else .012)]
        group=('triple','rough','single','chain')[k] if not braking else ('wide','high','movingWide','movingHigh')[2*int(moving)+k%2]
        bias=[u(-a,a) for a in [.01]*3+[.001]*3]
        drift=[u(-a,a) for a in [.010]*3+[.001]*3]
        noise=int(rng.integers(1,2**31))
        yield dict(name='apex_'+split+str(i),sequence=seq,speed=speed,domain=dom,surfaces=surfaces,
                   impulses=impulses,motions=motions,miss=miss,group='pair' if paired else group,noise=noise,bias=bias,drift=drift)

def practice(split):
    """Extra examples for matched exploration. No evaluation stream is accessed."""
    if split not in ('identify','train','route','validate','inspect'):raise ValueError(split)
    for i,s in enumerate(courses(split)):
        if split in ('identify','validate','inspect') or i%3!=2:
            s['speed']=round(1.86+((i*53)%81)*.001,6)
        if i%5!=4 or split in ('identify','validate','inspect'):
            s['sequence']=s['sequence'][:1]
            s['motions']=s['motions'][:1]
            s['impulses']=[v for v in s['impulses'] if v[0]<5.]
            s['surfaces']=[]
        yield s
