"""Locked, paired full-physics evaluation; resample pairs, never individual steps."""
import hashlib,json,sys,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .arc_world import generate
from .arc_policy import Arc, ROOT, PRIOR
from .orbit_trial import trial
from .select_phase import save

ARMS=('arc','orbit','calibrated','avoid','rule','matched','shared','short','blind','off','easy')
OLD=('orbit','calibrated','avoid')


def digest():
    files=[ROOT/(k+'.json') for k in ('arc','blind','short','easy')]+[PRIOR/'policy.json']
    files+=[ROOT/(k+'.jsonl') for k in ('trim','train','chain','tight')]
    files+=[ROOT.parent.parent/(k+'.py') for k in ('arc_policy','arc_world','arc_fit','arc_eval','orbit_trial','orbit_world','drive_server')]
    files+=[ROOT.parent.parent/(k+'.js') for k in ('arc_policy','jump_vision','drive_adapter')]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def actor(arm):
    if arm in OLD:
        from .orbit_eval import actor as previous
        return previous('learned' if arm=='orbit' else arm)
    return Arc(arm)


def matches(a,r):
    if isinstance(a,Arc):
        return (all(a.align(e['state'])==e['align'] for e in r['approaches'])
                and all(a.choose(e['obs'])==e['a'] and ('tail' not in e or a.pace(e['tail'])==e['return'])
                        for e in r['events']))
    return all(a(e['obs'])==e['a'] for e in r['events'])


def paired(job):
    row,arms=job
    runs={}
    reuse={}
    for arm in arms:
        a=actor(arm)
        if arm not in ('arc','orbit'):
            for other,r in runs.items():
                if (arm in OLD)==(other in OLD) and matches(a,r):
                    reuse[arm]=other
                    runs[arm]=r
                    break
        if arm not in runs:
            runs[arm]=trial(row,a)
    return dict(scene=row,runs=runs,reused=reuse)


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
        a,b=([g['runs'][name] for g in rows] for name in ('arc',arm))
        passed=np.array([int(x['passed'])-int(y['passed']) for x,y in zip(a,b)])
        common=np.array([x['passed'] and y['passed'] for x,y in zip(a,b)])
        metrics={}
        for key in ('t','joules'):
            x,y=[np.array([r['end'][key] for r in batch]) for batch in (a,b)]
            if common.any():
                metrics[key]=dict(arc=x[common].mean(),other=y[common].mean(),difference_ci=stats(x-y,common))
        out[arm]=dict(n=len(rows),states=dict(Counter(r['state'] for r in b)),passed=sum(r['passed'] for r in b),
                      wins=int((passed>0).sum()),losses=int((passed<0).sum()),delta_ci=stats(passed),
                      common=int(common.sum()),**metrics,
                      requests=dict(Counter(e['a'] for r in b for e in r['events'])),
                      executed=dict(Counter(e.get('executed','veto') for r in b for e in r['events'])),
                      air=sum(e.get('active_air',0)>0 for r in b for e in r['events']),
                      recoveries=sum(e['align'] for r in b for e in r.get('approaches',[])),
                      abs_y=np.mean([abs(r['y']) for r in b]),abs_yaw=np.mean([abs(r['yaw']) for r in b]))
    return out


def history():
    for split in ('test','novel'):
        for g in json.loads((PRIOR/(split+'.json')).read_text())['rows']:
            yield g['scene']


def run(stage,n):
    frozen=digest()
    if stage=='lock':
        save(ROOT/'lock.json',frozen)
        return
    if stage!='dev':
        assert frozen==json.loads((ROOT/'lock.json').read_text())
    old=stage=='history'
    scenes=list(history() if old else generate(stage))
    arms=('arc','orbit','rule','off','matched') if old else ARMS
    rows=[]
    start=time.time()
    with ProcessPoolExecutor(n) as pool:
        for i,g in enumerate(pool.map(paired,[(s,arms) for s in scenes]),1):
            rows.append(g)
            if i%4==0:
                print(stage,i,round(time.time()-start,1),flush=True)
    assert frozen==digest()
    totals=summary(rows,not old)
    save(ROOT/(stage+'.json'),dict(weights=frozen,rows=rows,summary=totals))
    for k,d in totals.items():
        print(k,d['states'],d['recoveries'],flush=True)
    if stage=='shift':
        prev=json.loads((ROOT/'hold.json').read_text())
        assert prev['weights']==frozen
        save(ROOT/'combined.json',summary(prev['rows']+rows))


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 6)
