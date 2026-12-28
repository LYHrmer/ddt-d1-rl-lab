"""Mirrored test families, unpaired random training families, no name in the actor."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .tack_policy import ROOT,Tack,ACTIONS
from .sail_world import box
from .sail_trial import trial

SPLITS={'train':(409177,64),'dev':(573119,10),'blind':(921578,64),'shift':(336483,32)}


def generate(split):
    seed,n=SPLITS[split]
    rng=np.random.default_rng(seed)
    def u(lo,hi):
        return round(rng.uniform(lo,hi),5)
    shift=split=='shift'
    def rail(x,h):
        return dict(x=x,h=h,y=u(-.055,.055),w=u(1.0,1.7),d=u(.029,.056),block=0.)
    for i in range(n):
        x=u(2.4,2.75)
        a=rail(x,u(.135,.186))
        if i%6 in (0,1,3):
            a.update(block=u(.62,.94),h=u(.07,.10))
        if i%6 in (2,5):
            a.update(d=u(.18,.345),h=u(.063,.104))
        if shift:
            a['w']=u(.88,.99) if i%2 else u(1.71,1.86)
        spread=.065 if shift else .04
        row=dict(speed=u(.42,.78),domain={k:u(1-spread,1+spread) for k in ('mass','inertia','damping')})
        b=rail(x+u(5.25,6.4),u(.035,.066) if i%2 else u(.092,.108))
        c=rail(b['x']+u(4.56,5.46),u(.014,.06) if i%3 else u(.094,.108))
        if i%4 in (1,2):
            a['x'],b['x']=b['x'],x
            seq=[b,a,c]
        else:
            seq=[a,b,c]
        width=a['w']/2
        dx=u(.74,1.54)
        late=u(1.71,2.28)
        near=width+u(.37,.73)
        far=u(.57,1.08)
        if i%7==0:
            near=width+u(.74,1.02)
            late=u(1.30,1.84)
        if i%7==3:
            dx=u(1.22,1.75)
            near=width+u(.53,.93)
            far=u(.68,1.34)
        if i%7==5:
            near,far=far,near
        if i%8==1:
            near=width+u(.43,.59)
            late=u(1.70,1.91)
        if shift:
            late-=u(.04,.18)
        length=u(.48,.72) if shift else u(.16,.46)
        height=u(.46,.67)
        for sign in ((int(rng.choice([-1,1])),) if split=='train' else (1,-1)):
            wings=[]
            for offset,lo,side in ((dx,near,sign),(late,far,-sign)):
                wings.append(box('wall',a['x']+offset+length/2,side*(lo+2.55)/2,
                                 length/2,(2.55-lo)/2,height))
            yield dict(row,name=f'tack_{split}{i}{"L" if sign>0 else "R"}',sequence=seq,wings=wings,
                       decision=seq.index(a))


def collect(item):
    row,side=item
    runs=[]
    for k in range(6):
        run=trial(row,Tack(forced=(side,k)))
        runs.append(run)
    return runs


if __name__=='__main__':
    start=time.monotonic()
    ROOT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(8) as pool:
        for part in ('train','dev'):
            rows=list(generate(part))
            results=pool.map(collect,[(row,i) for row in rows for i in range(2)])
            with (ROOT/(part+'.jsonl')).open('x') as f:
                for row in rows:
                    runs=next(results)+next(results)
                    print(json.dumps(dict(scene=row,runs=runs),separators=(',',':')),file=f,flush=True)
                    print(row['name'],round(time.monotonic()-start,1),''.join('+' if r['passed'] else r['state'][0] for r in runs),flush=True)
