"""Vault evaluation. Only the simulator and offline scoring see physical state."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib,sys,time,os
import numpy as np
import mujoco as mj
from . import keel_eval as previous
from .axis_eval import describe as paired
from .vault_course import courses
from .vault_trial import run,control
from .vault_value import read,save,ROOT
from .vault_gap import features,predict,unpack
from .vault_policy import initial

ARMS=('vault','rule','keel','shared','no_gap','no_timing','no_delay','no_preview','initial')
PRIMARY=('rule','keel')
BRAKE=('vault','keel')
SETS=('test','stress','archive','regression','brake','old_brake')


def digest():
    base=ROOT.parent.parent
    assert previous.digest()==previous.read('lock')
    files=[base/('vault_'+n+'.py') for n in ('course','gap','returns','value','policy','trial','fit','balance','eval','review','crossfit')]
    files+=[ROOT/(n+'.json') for n in ('returns','gap','crossfit','training','candidates','actor','rule','shared','selection_vault','selection_rule','selection_shared')]
    files+=[base/'VAULT_PROTOCOL.md',base/'results/keel/lock.json']
    files+=[base/'results/keel'/(n+'.json') for n in ('test','stress','brake','old_brake','regression')]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),brake=list(BRAKE),primary=list(PRIMARY))


def simulate(scene,mode,trace=None):
    if mode not in ARMS:raise ValueError(mode)
    opt=read(mode if mode in ('rule','shared') else 'actor')
    w=initial('vault') if mode=='initial' else opt['w']
    return run(scene,w,mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='vault' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['vault']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['vault']=item.pop('axis')
    return stats


def extend(s,a,r):
    # Continue the very same latched brake for another 4 s. No state reset.
    b=r['brake']
    if not b or not b['safe']:return dict(held=False,state='unsafe')
    assert a.braking==100 and a.veto and len(s.boxes)==1
    p=s.p
    m,d=p.m,p.d
    bar=m.geom('barrier_0').id
    parts=[i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]]==p.b and
           (m.geom_contype[i]&m.geom_conaffinity[bar] or m.geom_conaffinity[i]&m.geom_contype[bar])]
    assert set(p.w)<=set(parts)
    original=s.sensors.record
    gap=b['margin']
    rest=True
    def sample(plant,cmd):
        nonlocal gap,rest
        original(plant,cmd)
        gap=min(gap,min(float(mj.mj_geomDistance(m,d,i,bar,5.,None)) for i in parts))
        rest=rest and bool(np.linalg.norm(d.qvel[:3])<.05 and np.linalg.norm(d.qvel[3:6])<.15
                           and d.xmat[p.b,8]>.99 and d.ncon>0 and np.max(abs(d.qvel[9:22:4]))<1.)
    s.sensors.record=sample
    x=float(d.qpos[0])
    state='held'
    for i in range(200):
        fallen=s.advance(*control(a,s.est,None))
        if s.sensors.collision:state='collision';break
        if fallen:state='fallen';break
        if not rest:state='moved'
    return dict(held=state=='held' and gap>0.,seconds=a.braking*.02,state=state,
                minGap=gap,extraTravel=float(d.qpos[0])-x)


def evaluate(job):
    scene,arm,split=job
    aux={}
    kept=[]
    samples=[]
    prev=None
    check=arm=='keel' and split in ('test','stress')
    if check:net=unpack(read('gap'))
    def capture(s,a,first):
        nonlocal prev
        if first:kept.extend((s,a))
        if check:
            if a.start is not None and a.tick-a.start in (0,8):
                samples.append((len(a.events)-1,a.tick-a.start,predict(net,features(a,*prev))))
            prev=(float(s.est.travel[0]),s.est.speed)
    braking=split.endswith('brake') and arm=='vault'
    r=simulate(scene,arm,capture if check or braking else None)
    if braking:aux['hold']=extend(*kept,r)
    if check:
        # Score only the frozen action the value heads were trained to predict.
        # Right censor an unfinished axle unless it contacts the obstacle.
        predictions=[]
        for i,age,est in samples:
            actual=[]
            for k,x in enumerate(r['wheelMin'][i]):
                hit=any(j==i and part.startswith('FR'[k]) and part.endswith('_foot') for j,part in r['contacts'])
                complete=r['state']=='finish' or i+1<len(r['actions'])
                actual.append(0. if hit else min(.14,max(0.,x)) if complete else None)
            predictions.append(dict(index=i,age=age,predicted=est,actual=actual))
        aux['predictions']=predictions
    return r,aux


def same(new,old):
    return {k:v for k,v in new.items() if k!='wheelMin'}=={
        k:v for k,v in old.items() if k not in ('forecastMAE','forecastCount')}


def suite(split,pool):
    before=time.monotonic()
    lock=read('lock')
    assert lock==digest()
    original=None
    arms=ARMS
    if split in ('archive','old_brake','regression'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'regression':('regression',)}
        original=[r for k in keys[split] for r in previous.read(k)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('vault',) if split=='regression' else ('vault','keel')
    else:
        if split=='brake':arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    # Consecutive arms reuse only the compiled, unperturbed OEM model in
    # the worker-local one-entry cache. World, MjData, controller, readout,
    # actuator delay and perturbations are rebuilt for every single run.
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=len(arms)))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={})
        for m in arms:
            r,aux=next(it)
            row['runs'][m]=r
            row.update(aux)
        if original and split!='regression':
            assert same(row['runs']['keel'],original[i]['runs']['keel']),s['name']
        rows.append(row)
        if i%8==7:print(split,i+1,round(time.monotonic()-before,1),flush=True)
    assert digest()==lock
    stats=describe(rows,split.endswith('brake'))
    save(split,dict(lock=lock,rows=rows,stats=stats))
    print(split,[(k,v['success']) for k,v in stats.items()],flush=True)


def accuracy(rows):
    means=read('gap')['mean']
    results={}
    for k,key in enumerate(('front','rear')):
        for age in (0,8):
            data=[(p['actual'][k],p['predicted'][k]) for r in rows for p in r['predictions']
                  if p['age']==age and p['actual'][k] is not None]
            y,x=np.array(data).T
            results[key+str(age)]=dict(n=len(y),mae=float(np.mean(abs(y-x))),
                constantMAE=float(np.mean(abs(y-means[k]))),under20mm=int(sum(y<.02)),
                flagged=int(sum(x<.02)),correct=int(sum((y<.02)&(x<.02))),bias=float(np.mean(x-y)))
    return results


def report():
    sets={k:read(k) for k in SETS}
    assert all(o['lock']==digest() for o in sets.values())
    rows=sets['test']['rows']+sets['stress']['rows']
    stats=describe(rows)
    k,l=sorted(PRIMARY,key=lambda m:stats[m]['p'])
    stats[k]['holm']=min(1.,2*stats[k]['p'])
    stats[l]['holm']=max(stats[k]['holm'],stats[l]['p'])
    groups={k:describe([r for r in rows if r['scene']['group']==k]) for k in ('single','triple','chain','rough')}
    timing={}
    for arm in ARMS:
        events=[e for r in rows for e in r['runs'][arm]['actions']]
        timing[arm]={}
        for phase in ('tuck','extend','recover'):
            values=[e[phase+'Rear']-e[phase+'Front'] for e in events if phase+'Rear' in e and phase+'Front' in e]
            timing[arm][phase]=dict(n=len(values),ticks=Counter(values))
    save('summary',dict(all=stats,groups=groups,timing=timing,accuracy=accuracy(rows),
                        **{k:o['stats'] for k,o in sets.items()}))
    failures=[]
    for split,study in sets.items():
        for row in study['rows']:
            r=row['runs']['vault']
            def ok(g):
                return bool(g['brake'] and g['brake']['safe']) if split.endswith('brake') else g['fast']
            if not ok(r) or 'hold' in row and not row['hold']['held']:
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row.get('hold'),otherPassed=[k for k,v in row['runs'].items() if ok(v)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_VAULT_WORKERS','6'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():assert read('lock')==digest()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in SETS)
                    save('lock',digest())
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
