"""Lock policy selection and evaluation code before generating independent tracks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,sys,time,math
import numpy as np
from .flux_policy import ROOT,init
from .flux_fit import save
from .flux_course import courses
from .flux_trial import run
from .pulse_eval import read as prior,digest as pulse_digest,archive,historic

ARMS=('flux','pulse','initial','fixed','no_update','no_memory','parent','other_seed')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def digest():
    base=ROOT.parent.parent
    assert pulse_digest()==prior('lock')
    files=[base/('flux_'+name+'.py') for name in ('policy','course','trial','fit','adapt','eval')]
    files+=[ROOT/(name+'.json') for name in ('training','candidates','actor','adapt')]
    files+=[base/('pulse_'+name+'.py') for name in ('eval','moving')]
    return dict(pulse=prior('lock'),sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in files},arms=list(ARMS))


def simulate(scene,mode,trace=None):
    net=read('actor')
    weights=net['w']
    if mode=='initial':weights=init()
    if mode=='parent':weights=read('adapt')['parent']['w']
    if mode=='other_seed':
        weights=max((v for v in read('candidates') if v['epoch']>0 and v['seed']!=net['seed']),
                    key=lambda v:v['quality'])['w']
    return run(scene,weights,mode,trace,True)


def paired(scene):
    return dict(scene=scene,runs={mode:simulate(scene,mode) for mode in ARMS})


def regression(record):
    scene=record['scene'].copy()
    if 'motion' in scene:scene['motions']=[scene.pop('motion')]
    pulse=simulate(scene,'pulse')
    assert {k:pulse[k] for k in record['runs']['pulse']}==record['runs']['pulse'],scene['name']
    return dict(scene=scene,runs=dict(pulse=pulse,flux=simulate(scene,'flux')))


def describe(rows):
    result={}
    n=len(rows)
    idx=np.random.default_rng(645376).integers(n,size=(5000,n))
    def compare(a,b):
        return [round(float(x),4) for x in np.percentile((np.array(a)-np.array(b))[idx].mean(axis=1),[2.5,97.5])]
    for arm in rows[0]['runs']:
        main=[g['runs']['flux'] for g in rows]
        runs=[g['runs'][arm] for g in rows]
        wins=sum(a['fast'] and not b['fast'] for a,b in zip(main,runs))
        losses=sum(b['fast'] and not a['fast'] for a,b in zip(main,runs))
        ok=[r for r in runs if r['fast']]
        speeds=[v['speed'] for r in ok for v in r['rails']]
        shared=[(a,b) for a,b in zip(main,runs) if a['passed'] and b['passed']]
        costs={}
        if shared:
            k=np.random.default_rng(7532).integers(len(shared),size=(5000,len(shared)))
            for key in ('joules','t','peakW','tilt'):
                vs=np.array([[r['end'][key] if key!='tilt' else np.degrees(r['peak']) for r in pair] for pair in shared])
                costs[key]=dict(flux=vs[:,0].mean(),other=vs[:,1].mean(),
                                ci=np.percentile((vs[:,0]-vs[:,1])[k].mean(axis=1),[2.5,97.5]).tolist())
        result[arm]=dict(n=n,states=Counter(r['state'] for r in runs),passed=sum(r['passed'] for r in runs),
                         fast=len(ok),wins=wins,losses=losses,ci=compare([int(r['fast']) for r in main],[int(r['fast']) for r in runs]),
                         speeds=[min(speeds),float(np.mean(speeds)),max(speeds)] if speeds else [],
                         common=len(shared),cost=costs)
    return result


def main(part):
    if part=='history':
        with ProcessPoolExecutor(3) as pool:
            rows=list(pool.map(historic,archive('history')['rows']))
        assert rows==prior('history')
        save('history.json',rows)
        print('stable',Counter(s for _,s in rows),flush=True)
        return
    stamp=digest()
    if part=='lock':
        assert not any((ROOT/(name+'.json')).exists() for name in ('test','stress','lock'))
        assert len(read('actor')['w'])==80
        save('lock.json',stamp)
        return
    assert read('lock')==stamp
    old=part=='regression'
    batch=([g for name in ('test','stress','moving') for g in prior(name)['rows']] if old
           else list(courses(part)))
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(4 if old else 8) as pool:
        for i,g in enumerate(pool.map(regression if old else paired,batch),1):
            rows.append(g)
            if i%4==0:print(part,i,round(time.monotonic()-start,1),flush=True)
    assert stamp==digest()
    stats=describe(rows)
    save(part+'.json',dict(lock=stamp,stats=stats,rows=rows))
    print(part,[(k,v['fast']) for k,v in stats.items()],flush=True)
    if part=='stress':
        prev=read('test')
        assert prev['lock']==stamp
        rows=prev['rows']+rows
        groups={k:describe([r for r in rows if r['scene']['group']==k]) for k in ('triple','rough','moving','chain')}
        save('summary.json',dict(total=describe(rows),groups=groups))
        save('failures.json',[dict(name=g['scene']['name'],mode=k,**r)
              for g in rows for k,r in g['runs'].items() if not r['fast']])


if __name__=='__main__':
    for arg in sys.argv[1:]:main(arg)
