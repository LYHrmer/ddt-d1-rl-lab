"""Mirrored test families, unpaired random training families, no name in the actor."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .reef_policy import ROOT,Reef,PROFILES
from .sail_world import box
from .sail_trial import trial

SPLITS={'train':(313096,56),'dev':(612990,12),'blind':(824146,64),'shift':(553390,32)}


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
        if i%5 in (1,3):
            a.update(block=u(.62,.96),h=u(.07,.10))
        if i%5==2:
            a.update(d=u(.18,.32),h=u(.063,.104))
        if shift:
            a['w']=u(.88,.99) if i%2 else u(1.71,1.86)
        spread=.060 if shift else .032
        row=dict(speed=u(.42,.78),domain={k:u(1-spread,1+spread) for k in ('mass','inertia','damping')})
        b=rail(x+u(5.25,6.4),u(.035,.066) if i%2 else u(.092,.108))
        c=rail(b['x']+u(4.62,5.65),u(.014,.06) if i%3 else u(.094,.108))
        if i%3==2:
            a['x'],b['x']=b['x'],x
            seq=[b,a,c]
        else:
            seq=[a,b,c]
        width=a['w']/2
        dx=u(.73,1.56)
        late=u(1.68,2.35)
        near=width+u(.32,.82)
        far=u(.57,1.09)
        if i%7==0:
            near=width+u(.74,1.02)
            late=u(1.30,1.84)
        if i%7==3:
            dx=u(1.22,1.75)
            near=width+u(.53,.93)
            far=u(.68,1.34)
        if i%7==5:
            near,far=far,near
        if shift:
            late-=u(.02,.17)
        length=u(.46,.68) if shift else u(.16,.46)
        height=u(.46,.65)
        for sign in ((int(rng.choice([-1,1])),) if split=='train' else (1,-1)):
            wings=[]
            for offset,lo,side in ((dx,near,sign),(late,far,-sign)):
                wings.append(box('wall',a['x']+offset+length/2,side*(lo+2.55)/2,
                                 length/2,(2.55-lo)/2,height))
            yield dict(row,name=f'reef_{split}{i}{"L" if sign>0 else "R"}',sequence=seq,wings=wings,
                       decision=seq.index(a))


def branch(row):
    k=row['decision']
    runs=[]
    for side in (3,4):
        for index in range(len(PROFILES)):
            r=trial(row,Reef((k,side,index)))
            runs.append(r)
    return dict(scene=row,runs=runs)


if __name__=='__main__':
    import sys
    split=sys.argv[1] if len(sys.argv)>1 else 'train'
    if split not in ('train','dev'):
        raise ValueError('Cannot collect test branches')
    start=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        with (ROOT/(split+'.jsonl')).open('w') as f:
            for g in pool.map(branch,generate(split)):
                print(json.dumps(g,separators=(',',':')),file=f,flush=True)
                print(g['scene']['name'],round(time.monotonic()-start,1),
                      ''.join('+' if r['passed'] else '-' for r in g['runs']),flush=True)
