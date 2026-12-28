"""Predefined independent paired layouts. Train and dev branch both ways."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .sail_policy import Sail,ROOT
from .sail_world import box
from .sail_trial import trial

SPLITS={'train':(704291,84),'dev':(589172,16),'blind':(971203,100),'shift':(816420,48)}

def generate(split):
    seed,n=SPLITS[split]
    rng=np.random.default_rng(seed)
    def u(lo,hi):
        return round(rng.uniform(lo,hi),5)
    shift=split=='shift'
    def rail(x,h):
        return dict(x=x,h=h,y=u(-.05,.05),w=u(1.0,1.7),d=u(.029,.056),block=0.)
    for i in range(n):
        x=u(2.4,2.75)
        a=rail(x,u(.135,.186))
        if i%4==1:
            a.update(block=u(.63,.94),h=u(.07,.10))
        if i%4==2:
            a.update(d=u(.18,.32),h=u(.063,.104))
        if shift:
            a['w']=u(.9,.99) if i%2 else u(1.71,1.84)
        spread=.056 if shift else .03
        row=dict(speed=u(.42,.78),domain={k:u(1-spread,1+spread) for k in ('mass','inertia','damping')})
        b=rail(x+u(5.25,6.4),u(.035,.066) if i%2 else u(.092,.108))
        c=rail(b['x']+u(4.62,5.65),u(.014,.06) if i%3 else u(.094,.108))
        if i%3==2:
            a['x'],b['x']=b['x'],x
            seq=[b,a,c]
        else:
            seq=[a,b,c]
        # Competing gaps. A generous early opening can still strike a wheel,
        # while a narrower late one may clear during the return manoeuvre.
        gate=a['w']/2+.63
        dx=u(.73,1.56)
        late=u(1.75,2.36)
        near=gate+u(-.27,.19)
        far=u(.57,1.08)
        if i%5==0:
            near=gate+u(.20,.42)
            late=u(1.30,1.84)
        if i%5==3:
            dx=u(1.22,1.75)
            near=gate+u(-.04,.33)
            far=u(.68,1.34)
        if i%10==9:
            near,far=far,near
        length=u(.16,.46)
        height=u(.46,.65)
        for sign in (1,-1):
            wings=[]
            for offset,lo,side in ((dx,near,sign),(late,far,-sign)):
                wings.append(box('wall',a['x']+offset+length/2,side*(lo+2.55)/2,
                                 length/2,(2.55-lo)/2,height))
            yield dict(row,name=f'{split}{i}{"L" if sign>0 else "R"}',sequence=seq,wings=wings,
                       decision=seq.index(a))

def branch(row):
    runs=[trial(row,Sail(side=(row['decision'],a))) for a in (3,4)]
    return dict(scene=row,runs=runs)

if __name__=='__main__':
    import sys
    with ProcessPoolExecutor(7) as pool:
        for split in sys.argv[1:]:
            assert split in ('train','dev')
            with (ROOT/(split+'.jsonl')).open('w') as f:
                for g in pool.map(branch,generate(split)):
                    print(json.dumps(g,separators=(',',':')),file=f,flush=True)
                    print(g['scene']['name'],*[r['state'] for r in g['runs']],flush=True)
