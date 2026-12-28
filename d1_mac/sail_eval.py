"""Lock before opening blind or shift. Resample the mirror pair as a unit."""
import json,hashlib,sys,time
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .arc_eval import digest as previous
from .sail_data import generate
from .sail_policy import ROOT,OLD,Sail,Arc
from .sail_trial import trial
from .select_phase import save


def digest():
    base=ROOT.parent.parent
    items=[ROOT/'policy.json',ROOT/'train.jsonl',ROOT/'dev.jsonl']
    items+=[base/(p+'.py') for p in ('sail_world','sail_trial','sail_policy','sail_data','sail_fit','sail_eval',
                                    'visual_model','jump_vision','orbit_policy','p0_meter')]
    return dict(arc=previous(),sail={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in items})


def actor(arm):
    return Arc() if arm=='arc' else Sail(arm)


def matches(a,r):
    if not all(a.align(e['state'])==e['align'] for e in r['approaches']):
        return False
    for e in r['events']:
        a.sweep=e['sweep']
        if a.choose(e['obs'])!=e['a'] or ('tail' in e and a.pace(e['tail'])!=e['return']):
            return False
    return True


def paired(job):
    scene,arms=job
    runs={}
    reuse={}
    for arm in arms:
        if arm not in ('arc','early','free'):
            for other,r in runs.items():
                if other not in ('arc','early','free') and matches(actor(arm),r):
                    runs[arm]=r
                    reuse[arm]=other
                    break
        if arm not in runs:
            runs[arm]=trial(scene,actor(arm))
    return dict(scene=scene,runs=runs,reused=reuse)

def summary(rows,pair=True):
    out={}
    groups=len(rows)//(2 if pair else 1)
    idx=np.random.default_rng(6428).integers(groups,size=(5000,groups))
    def stats(x,mask=None):
        x=np.array(x)
        if mask is None:
            mask=np.ones_like(x)
        def group(v):
            return np.asarray(v).reshape(groups,-1).sum(1)[idx].sum(1)
        d=group(mask)
        if not np.any(d):
            return None
        return np.percentile(group(mask*x)[d>0]/d[d>0],[2.5,97.5]).tolist()
    for arm in rows[0]['runs']:
        a,b=([g['runs'][name] for g in rows] for name in ('sail',arm))
        passed=np.array([int(x['passed'])-int(y['passed']) for x,y in zip(a,b)])
        common=np.array([x['passed'] and y['passed'] for x,y in zip(a,b)])
        metrics={}
        for key in ('t','joules'):
            x,y=[np.array([r['end'][key] for r in batch]) for batch in (a,b)]
            if common.any():
                metrics[key]=dict(sail=x[common].mean(),other=y[common].mean(),difference_ci=stats(x-y,common))
        out[arm]=dict(n=len(rows),states=dict(Counter(r['state'] for r in b)),passed=sum(r['passed'] for r in b),
                      wins=int((passed>0).sum()),losses=int((passed<0).sum()),delta_ci=stats(passed),
                      common=int(common.sum()),**metrics,
                      requests=dict(Counter(e['a'] for r in b for e in r['events'])),
                      executed=dict(Counter(e.get('executed','veto') for r in b for e in r['events'])),
                      air=sum(e.get('active_air',0)>0 for r in b for e in r['events']),
                      recoveries=sum(e['align'] for r in b for e in r.get('approaches',[])),
                      abs_y=np.mean([abs(r['y']) for r in b]),abs_yaw=np.mean([abs(r['yaw']) for r in b]))
    return out


def read(stage):
    return json.loads((ROOT/(stage+'.json')).read_text())


def layouts(stage):
    if stage in ('history','legacy'):
        for part in (('history',) if stage=='history' else ('hold','shift')):
            for g in json.loads((OLD/(part+'.json')).read_text())['rows']:
                yield g['scene']
    else:
        yield from generate(stage)


def run(stage,n=7):
    frozen=digest()
    if stage=='lock':
        assert not (ROOT/'blind.json').exists()
        save(ROOT/'lock.json',frozen)
        return
    assert frozen==read('lock')
    rows=[]
    start=time.time()
    arms=('sail','rule','matched','prior','short','arc')
    if stage=='history':
        arms+=('early','free')
    with ProcessPoolExecutor(n) as pool:
        for i,g in enumerate(pool.map(paired,[(s,arms) for s in layouts(stage)]),1):
            rows.append(g)
            if i%8==0:
                print(stage,i,round(time.time()-start,1),flush=True)
    assert frozen==digest()
    totals=summary(rows,stage!='history')
    save(ROOT/(stage+'.json'),dict(weights=frozen,rows=rows,summary=totals))
    for k,d in totals.items():
        print(k,d['states'],d['delta_ci'],flush=True)
    if stage=='shift':
        prev=read('blind')
        assert prev['weights']==frozen
        save(ROOT/'combined.json',summary(prev['rows']+rows))


if __name__=='__main__':
    for stage in sys.argv[1:]:
        run(stage)
