"""Members of a pair share everything except the side of a physical baffle."""
import numpy as np
from .nav_world import box

SEEDS=dict(trim=38041,tight=29072,chain=84202,train=84201,dev=98643,hold=11731,shift=64083)
SIZES=dict(trim=96,tight=32,chain=24,train=40,dev=10,hold=20,shift=12)


def generate(split):
    rng=np.random.default_rng(SEEDS[split])
    def u(a,b):
        return round(rng.uniform(a,b),5)
    shift=split=='shift'
    for i in range(SIZES[split]):
        x=u(2.4,2.75)
        def rail(x,h):
            return dict(x=x,h=h,y=u(-.055,.055),w=u(.9,1.04) if shift and i%2 else u(1.05,1.65),
                        d=u(.031,.057),block=0.)
        a=rail(x,u(.135,.19))
        spread=.055 if shift else .032
        row=dict(speed=u(.42,.79),domain={k:u(1-spread,1+spread) for k in ('mass','inertia','damping')})
        if split=='trim':
            a['h']=u(.035,.07) if i%2 else u(.092,.11)
            yield dict(row,name=split+str(i),sequence=[a],start=[u(-.145,.145),u(-.026,.026)])
            continue
        # Independent short alternative and wide, open controls in every split.
        kind=('late','near','late','thick','narrow','open','late','blocked','near','late')[i%10]
        if kind=='thick':
            a.update(h=u(.059,.1),d=u(.19,.32))
        elif kind in ('narrow','open'):
            a.update(h=u(.045,.11))
        elif kind=='blocked':
            a.update(h=u(.06,.11),block=u(.68,.85))
        gap=u(4.55,5.25) if shift else u(5.25,6.4)
        b=rail(x+gap,u(.034,.075) if i%2 else u(.092,.112))
        c=rail(b['x']+u(4.16,5.35),u(.014,.065) if i%3 else u(.094,.111))
        if i%5==2:
            b.update(h=u(.136,.19))
        if split=='tight':
            b['x']=x+u(4.12,5.29)
            b['h']=u(.017,.109)
            c['x']=b['x']+u(4.2,5.63)
            a['h']=u(.133,.19)
            for side in (1,-1):
                yield dict(row,name=f'tight{i}{"L" if side>0 else "R"}',kind='short-gap',
                           sequence=[a,b,c],probe=3 if side==1 else 4)
            continue
        if split=='chain' or (shift and i%2):
            # Move the decision downstream of an actual crossing.
            b,x=a,a['x']+gap
            b['x']=x
            c['x']=x+u(4.6,5.55)
            a=rail(x-gap,u(.095,.109) if i%2 else u(.042,.066))
        start=u(.24,.65) if kind=='near' else u(1.63,1.88)
        lo=u(.63,.86)
        high=u(.46,.65)
        for side in (1,-1):
            walls=[]
            if kind!='open':
                walls.append(box('wall',x+start+.19,side*(lo+2.5)/2,.19,(2.5-lo)/2,high))
            if kind=='narrow':
                walls.append(box('wall',x+.7,-side*1.65,.9,.96,.48))
            if kind=='open':
                # A distant flank outside the swept wheel lanes.
                walls.append(box('wall',x+1.85,side*2.44,.23,.27,.54))
            yield dict(row,name=f'{split}{i}{"L" if side>0 else "R"}',kind=kind,
                       sequence=[a,b,c],wings=walls)
