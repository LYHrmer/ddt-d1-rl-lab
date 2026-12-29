"""Exploratory replay of optical vetoes after lock, with no fitting or selection.

Read the sensor history at the instant of a predicted stop, then join offline
labels. Compare with the existing no_brake arm which removes both soft speed
trim and forecast stops, keeping all independent hard guards.
"""
from collections import Counter
import json
import numpy as np
from .cedar_eval import simulate,check,read,save
from .span_review import type_of


def diagnostic(row,split):
    s=row['scene']
    saved=row['runs']['cedar']
    chief=[];packets=[];observed=[];truth=[];states=[]
    def trace(world,a,first):
        # Two disjoint output tapes. Ground truth never enters the observer.
        d=world.p.d
        truth.append(dict(x=float(d.qpos[0]),bar=[float(d.geom('barrier_'+str(k)).xpos[0])
            for k in range(len(s['sequence']))]))
        if first:
            observe=a.optics
            def tap(view,pos,yaw):
                observed.append([dict(view) if view else None,float(np.cos(yaw))])
                return observe(view,pos,yaw)
            a.optics=tap
            chief.append(a)
            def collect(x,y):
                packets.append((x.copy(),y.copy()))
                states.append(a.latent.copy())
            a.collect=collect
    result=simulate(s,'cedar',trace)
    assert json.loads(json.dumps(result))==saved
    a=chief[0]
    i=next(j for j,e in enumerate(a.effects) if e['index']==2)
    x,y=packets[i]
    assert y[12]>0 and x[23]==1 and abs(saved['brake']['t']-.02*i)<1e-8
    # Compare against known scene geometry only after closing the controller.
    k=len(result['actions'])
    target=s['sequence'][k] if k<len(s['sequence']) else None
    steps=[]
    for j in range(max(0,i-15),i+1):
        z,b=packets[j]
        if z[23] and z[24]==0:
            view,c=observed[j]
            edge=truth[j]['x']+view['front']*c
            humps=[abs(edge-v['x'])-v['hx'] for v in s.get('surfaces',[]) if v['kind']=='hump']
            delta=truth[j]['bar'][k]-target['d']*.5-edge if target else None
            steps.append(dict(tick=j+1,view=view,frontX=edge,humpResidual=min(humps,default=None),
                barAheadOfEdge=delta,height=.1+z[26].item()/16,depth=.11+z[27].item()/10,
                clipped=[bool(abs(z[t])>=1.5) for t in (26,27)],bad=bool(z[29]),unclear=bool(z[30]),
                badCountAtLeast=round(2*z[32]),hazard=b[12].item(),pitch=z[10].item()/8,
                stage=a.effects[j]['stage']))
    other=row['runs'].get('no_brake')
    if other is None:other=json.loads(json.dumps(simulate(s,'no_brake')))
    del chief[:]
    return dict(split=split,name=s['name'],expectedNext=k,command=i+1,state=type_of(result),
        target=target,rough=s['group']=='rough',history=steps,badCountAtLeast=round(2*x[32]),
        lastBad=bool(x[29]),lastUnclear=bool(x[30]),ageMs=round(1000*x[24]/7),
        softBefore=sum(e['index']==1 for e in a.effects[:i]),score=y[12].item(),
        features=x.tolist(),latent=states[i].tolist(),
        without=type_of(other),withoutFast=other['fast'],withoutReason=other['reason'],
        pivotFast=row['runs']['pivot']['fast'])


def audit(splits):
    check()
    data=[]
    for split in splits:
        rows=read(split)['rows']
        g=[diagnostic(r,split) for r in rows if r['runs']['cedar']['reason']=='forecast']
        print(split,len(g),Counter(v['expectedNext'] for v in g),Counter(v['badCountAtLeast'] for v in g),
              Counter(v['without'] for v in g),sum(v['withoutFast'] for v in g),flush=True)
        data.extend(g)
    check()
    return data



def bounds():
    # A sufficient condition, not an if-and-only-if rule. At deployment there
    # is no exploration noise. The leaky tanh state stays within [-1,1].
    w=np.array(read('actor')['model'][2][12])
    assert len(w)==68
    hmax=float(abs(w[52:]).sum())
    def lower(depth,height):
        lo=np.full(52,-1.5);hi=-lo
        lo[0]=hi[0]=1.
        lo[1:7]=hi[1:7]=0.  # minimize the single on-bit separately
        lo[7]=0.
        lo[23]=hi[23]=lo[29]=hi[29]=1.
        lo[26]=height
        lo[27]=depth
        lo[32]=1.  # at least two violations among most recent four
        lo[33]=0.
        lo[[30,34,35]]=0.
        hi[[30,34,35]]=1.
        return float(np.minimum(lo*w[:52],hi*w[:52]).sum()+min(w[1:7])-hmax)
    return dict(initCount=read('init')['model'][2][12][32],learnedCount=float(w[32]),hiddenBound=hmax,
                depthLower=lower(.8,-1.5),heightLower=lower(-1.1,.56))


def summarize(rows):
    if not rows:return dict(n=0)
    w=np.array(read('actor')['model'][2][12])
    g=[]
    for v in rows:
        packet=np.array(v['features']+v['latent'])
        assert np.all(abs(packet[:52])<=1.5) and np.all(abs(packet[52:])<=1.)
        assert abs(w@packet-v['score'])<1e-10
        latest=v['history'][-1]
        v['scoreLessCount']=v['score']-w[32]*packet[32]
        v['scoreLessDepth']=v['score']-w[27]*packet[27]
        g.append(latest)
    def span(values):return [min(values),max(values)]
    dist=[v['barAheadOfEdge'] for v in g if v['barAheadOfEdge'] is not None]
    return dict(n=len(rows),rough=sum(v['rough'] for v in rows),height=span([v['view']['height'] for v in g]),
        depth=span([v['view']['depth'] for v in g]),width=span([v['view']['width'] for v in g]),
        depthClipped=sum(v['clipped'][1] for v in g),age=Counter(v['ageMs'] for v in rows),
        hump=sum(v['humpResidual'] is not None and v['humpResidual']<=0 for v in g),
        barFurther=span(dist) if dist else [],bad=Counter(v['badCountAtLeast'] for v in rows),
        suffices=sum(v['badCountAtLeast']>=2 and v['lastBad'] for v in rows),
        countRemoved=span([v['scoreLessCount'] for v in rows]),depthRemoved=span([v['scoreLessDepth'] for v in rows]),
        outcomes=Counter(v['without'] for v in rows),fast=sum(v['withoutFast'] for v in rows),
        soft=sum(v['softBefore']>0 for v in rows),pivot=sum(v['pivotFast'] for v in rows))


def geometry():
    from .cedar_course import courses
    sequences=list(courses('stop_train'))
    goals=[s['sequence'][-1] for s in sequences]
    wide=[r for r in goals if r['d']>.19]
    return dict(n=len(goals),wide=len(wide),tall=sum(r['h']>.135 for r in goals),
        minHeight=min(r['h'] for r in wide),sideHumps={k:sum(len(s['surfaces']) for s in courses(k))
            for k in ('train','route','stop_train')})


if __name__=='__main__':
    rows=audit(('archive','test','stress'))
    groups={k:summarize([v for v in rows if (v['split']=='archive')==(k=='archive')])
            for k in ('archive','heldout')}
    print(bounds(),groups)
    save('stop_diagnosis',dict(bounds=bounds(),training=geometry(),groups=groups,rows=rows))
