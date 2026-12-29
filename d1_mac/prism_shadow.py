"""Non-actuating forecast on exact Keel trajectories for the previous 30 events."""
from concurrent.futures import ProcessPoolExecutor
import sys,math
import numpy as np
from . import vault_eval
from .prism_course import courses
from .prism_data import read,save,ROOT
from .prism_fit import learn,SEEDS,target
from .prism_policy import Prism
from .prism_value import unpack,predict
from .prism_trial import run


def record(row):
    samples=[]
    def capture(s,a,initial):
        if not initial:return
        # A passive copy of the new optical and proprioceptive history. No
        # change to Keel's phase progression, motor command or inference.
        update=a.update
        observe=a.observe
        a.edges=[]
        def sense(view,pos,v,rot,gyro,q,rate):
            a.proprio=[-rot[6]*20,gyro[1]*.5,(q[2]-q[10])*12,(rate[2]+rate[10])*.25,
                       (rate[3]+rate[11]-27.58*a.goal)*.25]
            return update(view,pos,v,rot,gyro,q,rate)
        def watch(view,pos,v,yaw,up):
            if view and .63<view['front']<3.55 and .025<=view['height']<=.135:
                x=pos+view['front']*math.cos(yaw)
                if a.edges and (a.tick-a.edges[-1][0]>12 or abs(x-a.edges[-1][1])>.19):
                    a.edges=[]
                a.edges=(a.edges+[(a.tick,x)])[-20:]
            observe(view,pos,v,yaw,up)
            if a.start is not None and a.tick-a.start in (0,8):
                samples.append((len(a.events)-1,a.tick-a.start,Prism.inputs(a,pos,v)))
        a.update=sense
        a.observe=watch
    r=run(row,None,'keel',capture)
    return r,r.pop('bodyMin'),samples


def collect(row):
    r,g,x=record(row)
    return dict(name=row['name'],x=[b for _,_,b in x],
                run=dict(fast=r['fast'],state=r['state'],gaps=g[0],hits=r['contacts'],
                         recovery=r['recovery'],energy=r['end']['joules']))


def train(rows):
    x=np.array([x for r in rows for x in r['x']])
    y=np.array([[target(r['run'])] for r in rows for x in r['x']])
    save('observer',dict(ensemble=[learn(x,y,seed,False) for seed in SEEDS]))


def check_row(row):
    r,_,samples=record(row['scene'])
    assert r==row['runs']['keel']
    model=unpack(read('observer'))
    events=[]
    for (j,age,x),prev in zip(samples,row['predictions'],strict=True):
        assert (j,age)==(prev['index'],prev['age'])
        pred=predict(model,x)[0]
        events.append(dict(name=row['scene']['name'],index=j,age=age,y=prev['actual'][1],
                           old=prev['predicted'][1],mean=pred[1],lower=pred[12],risk=pred[7]))
    return events


if __name__=='__main__':
    action=sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        if action=='train':
            assert not (ROOT/'lock.json').exists()
            rows=list(pool.map(collect,courses('train')))
            save('reference',rows)
            train(rows)
        elif action=='audit':
            from .prism_eval import check
            check()
            old=[r for r in vault_eval.read('stress')['rows'] if r['scene']['motions'][0][-1]=='beat']
            data=[p for r in pool.map(check_row,old) for p in r]
            save('legacy_detection',data)
