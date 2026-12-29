"""Sealed Axis study. Held-out scenes are constructed only after selection."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from .axis_policy import ROOT
from .axis_course import courses
from .axis_fit import save
from .axis_trial import run
from .flux_eval import digest as old_digest,read as previous

ARMS=('axis','rule','clock','flux','shared','no_update','no_memory','other_seed')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def digest():
    base=ROOT.parent.parent
    assert old_digest()==previous('lock')
    paths=[base/('axis_'+name+'.py') for name in
           ('sensor','vision','motor','policy','course','trial','fit','eval')]
    paths+=[ROOT/(name+'.json') for name in ('actor','rule','clock','training','candidates')]
    paths+=[base/name for name in ('d435.py','env.py','energy_meter.py','pulse_trial.py','flux_eval.py','AXIS_PROTOCOL.md')]
    return dict(parent=hashlib.sha256((ROOT.parent/'flux/lock.json').read_bytes()).hexdigest(),
                sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                arms=list(ARMS),brake=['axis','zero'],primary=['axis','rule'])


def simulate(scene,mode,trace=None):
    net=read(mode if mode in ('rule','clock') else 'actor')
    if mode=='other_seed':
        net=max((v for v in read('candidates') if v['mode']=='axis' and v['seed']!=net['seed']),
                key=lambda v:v['quality'])
    return run(scene,net['w'],mode,trace,True)


def evaluate(job):
    scene,arm=job
    return simulate(scene,arm)


def compare(a,b,seed=3625):
    delta=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    indices=np.random.default_rng(seed).integers(len(a),size=(10000,len(a)))
    return dict(axis=float(np.mean(a)),other=float(np.mean(b)),n=len(a),delta=float(delta.mean()),
                ci=np.percentile(delta[indices].mean(axis=1),[2.5,97.5]).tolist())


def describe(rows,brake=False):
    def passed(r):
        return bool(r['brake'] and r['brake']['safe']) if brake else r['fast']
    result={}
    main=[row['runs']['axis'] for row in rows]
    for arm in rows[0]['runs']:
        tests=[row['runs'][arm] for row in rows]
        a=[passed(r) for r in main]
        b=[passed(r) for r in tests]
        wins=sum(i and not j for i,j in zip(a,b))
        losses=sum(j and not i for i,j in zip(a,b))
        n=wins+losses
        prob=min(1.,2.*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
        shared=[(x,y) for x,y in zip(main,tests) if passed(x) and passed(y)]
        metrics={}
        if shared:
            for key in (['distance','margin','rest','peak'] if brake else ['joules','t','peakW','peak','gap']):
                def value(r):
                    if key=='peak':return math.degrees(r['peak'])
                    if key=='gap':return min(l['gap'] for l in r['rails'])
                    return r['brake' if brake else 'end'][key]
                metrics[key]=compare([value(x) for x,_ in shared],[value(y) for _,y in shared])
        speeds=[v['speed'] for r in tests if r['fast'] for v in r['rails']]
        stops=[r['brake'] for r in tests if r['brake']]
        result[arm]=dict(states=Counter(r['state'] for r in tests),fast=sum(r['fast'] for r in tests),
            stops=len(stops),safe=sum(b['safe'] for b in stops),n=len(rows),success=sum(b),
            wins=wins,losses=losses,p=prob,rate=compare(a,b),common=metrics,
            speeds=[min(speeds),float(np.mean(speeds)),max(speeds)] if speeds else [],
            medianRMSE=np.median([r['rmse'] for r in tests],axis=0).tolist())
    return result


def suite(split,workers):
    lock=read('lock')
    assert digest()==lock
    arms=ARMS
    if split=='brake':arms=('axis','zero')
    if split=='history':
        from .pulse_eval import archive,historic
        with ProcessPoolExecutor(workers) as pool:
            rows=list(pool.map(historic,archive('history')['rows']))
        save('history.json',rows)
        return
    if split=='regression':
        scenes=[]
        for name in ('test','stress','regression'):
            for g in previous(name)['rows']:
                scene=g['scene'].copy()
                if 'motion' in scene:scene['motions']=[scene.pop('motion')]
                scene['noise']=len(scenes)+872901
                scenes.append(scene)
        arms=('axis',)
    else:
        if split not in ('test','stress','brake'):raise ValueError(split)
        scenes=list(courses(split))
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        it=iter(pool.map(evaluate,[(s,m) for s in scenes for m in arms]))
        for i,s in enumerate(scenes):
            rows.append(dict(scene=s,runs={m:next(it) for m in arms}))
            if i%8==7:print(split,i+1,flush=True)
    assert digest()==lock
    stats=describe(rows,split=='brake')
    save(split+'.json',dict(lock=lock,rows=rows,stats=stats))
    print(split,[(m,v['success']) for m,v in stats.items()],flush=True)


def report():
    sets={name:read(name) for name in ('test','stress','brake','regression')}
    assert all(o['lock']==digest() for o in sets.values())
    rows=sets['test']['rows']+sets['stress']['rows']
    groups={k:describe([g for g in rows if g['scene']['group']==k]) for k in ('single','triple','chain','rough')}
    events=[e for g in rows for e in g['runs']['axis']['actions']]
    timing={}
    for phase in ('tuck','extend','recover'):
        delta=[e[phase+'Rear']-e[phase+'Front'] for e in events if phase+'Rear' in e and phase+'Front' in e]
        timing[phase]=dict(pairs=len(delta),different=sum(bool(x) for x in delta),rearMinusFrontTicks=Counter(delta))
    stats=describe(rows)
    save('summary.json',dict(all=stats,groups=groups,timing=timing,
                            **{n:o['stats'] for n,o in sets.items()}))
    failures=[]
    for n,o in sets.items():
        for row in o['rows']:
            r=row['runs']['axis']
            passed=(r['brake'] and r['brake']['safe']) if n=='brake' else r['fast']
            if passed:continue
            failures.append(dict(dataset=n,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                                 brake=r['brake'],reason=r['reason'],otherPassed=[k for k,v in row['runs'].items()
                                 if (bool(v['brake'] and v['brake']['safe']) if n=='brake' else v['fast'])]))
    save('failures.json',failures)
    print('combined',[(m,v['success'],v['wins'],v['losses'],v['p']) for m,v in stats.items()])


if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='lock':
            if (ROOT/'lock.json').exists():
                assert digest()==read('lock')
            else:
                assert not any((ROOT/(n+'.json')).exists() for n in ('test','stress','brake'))
                save('lock.json',digest())
            print('locked',flush=True)
        elif action=='report':report()
        else:suite(action,8)
