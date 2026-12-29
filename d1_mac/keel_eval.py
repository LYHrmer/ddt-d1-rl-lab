"""Predeclared, paired comparisons. Historical regressions stay separate."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,math,sys
import numpy as np
from .keel_policy import ROOT,SIZE
from .keel_course import courses
from .keel_fit import save
from .keel_trial import run
from . import axis_eval as prior

ARMS=('keel','rule','flux','axis','shared','legacy_prediction','no_update','inertial','initial','other_seed')
BRAKE=('keel','late_brake','axis')
PRIMARY=('rule','flux')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def digest():
    base=ROOT.parent.parent
    assert prior.digest()==prior.read('lock')
    files=[base/('keel_'+n+'.py') for n in ('course','trial','sensor','policy','eval','fit','audit','hold')]
    files+=[ROOT/(n+'.json') for n in ('training','candidates','actor','rule','shared')]
    files+=[base/'KEEL_PROTOCOL.md',base/'results/axis/lock.json',base/'results/axis/brake.json']
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),brake=list(BRAKE),primary=list(PRIMARY))


def simulate(scene,mode,trace=None):
    # Only the unmodified historical comparator re-enters the archived simulator.
    if mode=='axis' and 'bias' not in scene:
        return prior.simulate(scene,'axis',trace)
    opt=read(mode if mode in ('rule','shared') else 'actor')
    if mode=='other_seed':
        opt=max((v for v in read('candidates') if v['mode']=='keel' and v['seed']!=opt['seed']),
                key=lambda v:v['quality'])
    return run(scene,opt['w'] if mode!='initial' else [0.]*SIZE,mode,trace,True)


def evaluate(job):
    return simulate(*job)


def describe(rows,brake=False):
    aliases={'keel':'axis','axis':'previous'}
    mapped=[dict(runs={aliases.get(k,k):r for k,r in row['runs'].items()}) for row in rows]
    summary=prior.describe(mapped,brake)
    result={}
    for key in rows[0]['runs']:
        data=summary[aliases.get(key,key)]
        for item in [data['rate'],*data['common'].values()]:
            item['keel']=item.pop('axis')
        result[key]=data
    return result


def run_suite(split,workers=8):
    lock=read('lock')
    assert lock==digest()
    arms=ARMS
    if split=='history':
        from .pulse_eval import archive,historic
        with ProcessPoolExecutor(workers) as pool:
            save('history.json',list(pool.map(historic,archive('history')['rows'])))
        return
    if split=='old_brake':
        original=prior.read('brake')['rows']
        scenes=[r['scene'] for r in original]
        arms=BRAKE
    elif split=='regression':
        scenes=[g['scene'] for part in ('test','stress','regression') for g in prior.read(part)['rows']]
        arms=('keel',)
    else:
        if split not in ('test','stress','brake'):raise ValueError(split)
        if split=='brake':arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        it=iter(pool.map(evaluate,[(s,m) for s in scenes for m in arms]))
        for i,s in enumerate(scenes):
            row=dict(scene=s,runs={m:next(it) for m in arms})
            if split=='old_brake':assert row['runs']['axis']==original[i]['runs']['axis']
            rows.append(row)
            if i%8==7:print(split,i+1,flush=True)
    assert digest()==lock
    stats=describe(rows,split.endswith('brake'))
    save(split+'.json',dict(lock=lock,rows=rows,stats=stats))
    print(split,[(m,v['success']) for m,v in stats.items()],flush=True)


def report():
    sets={n:read(n) for n in ('test','stress','brake','old_brake','regression')}
    assert all(o['lock']==digest() for o in sets.values())
    rows=sets['test']['rows']+sets['stress']['rows']
    stats=describe(rows)
    k,l=sorted(PRIMARY,key=lambda m:stats[m]['p'])
    stats[k]['holm']=min(1.,2*stats[k]['p'])
    stats[l]['holm']=max(stats[k]['holm'],stats[l]['p'])
    groups={k:describe([r for r in rows if r['scene']['group']==k]) for k in ('single','triple','chain','rough')}
    events=[e for g in rows for e in g['runs']['keel']['actions']]
    timing={}
    for phase in ('tuck','extend','recover'):
        delta=[e[phase+'Rear']-e[phase+'Front'] for e in events if phase+'Rear' in e and phase+'Front' in e]
        timing[phase]=dict(pairs=len(delta),different=sum(bool(x) for x in delta),rearMinusFrontTicks=Counter(delta))
    save('summary.json',dict(all=stats,groups=groups,timing=timing,**{n:o['stats'] for n,o in sets.items()}))
    failures=[]
    for n,o in sets.items():
        for row in o['rows']:
            r=row['runs']['keel']
            def success(a):
                return bool(a['brake'] and a['brake']['safe']) if n.endswith('brake') else a['fast']
            if not success(r):
                failures.append(dict(dataset=n,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                                     brake=r['brake'],reason=r['reason'],
                                     otherPassed=[k for k,v in row['runs'].items() if success(v)]))
    save('failures.json',failures)
    print('combined',[(m,v['success'],v['wins'],v['losses'],v.get('holm')) for m,v in stats.items()])


if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='lock':
            if (ROOT/'lock.json').exists():
                assert digest()==read('lock')
            else:
                assert not any((ROOT/(n+'.json')).exists() for n in ('test','stress','brake','old_brake'))
                save('lock.json',digest())
            print('locked',flush=True)
        elif action=='report':report()
        else:run_suite(action)
