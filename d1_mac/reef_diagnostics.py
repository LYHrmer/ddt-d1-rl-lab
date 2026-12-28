"""Post-lock analyses only. Never used by training, model selection or deployment."""
import sys
from concurrent.futures import ProcessPoolExecutor
from .reef_flex_eval import ROOT, read, base, digest, save, integrate, matches, summary, Flex, trial
from .reef_audit import sign_test


def restrict(pair):
    current, first = pair
    scene = current['scene']
    assert scene == first['scene']
    runs = {k: current['runs'][k] for k in ('reef','sail')}
    contacts = {k: current['contacts'][k] for k in runs}
    reuse = {}
    for arm in ('tight','gate','speed','safety'):
        for source,group in [('flex',current), ('first',first)]:
            for k,r in group['runs'].items():
                if k == 'sail' or not matches(arm,r):
                    continue
                reuse[arm] = [source,k]
                runs[arm],contacts[arm] = r,group['contacts'][k]
                break
            if arm in reuse:
                break
        if arm not in reuse:
            runs[arm],contacts[arm] = integrate(scene,arm)
        assert matches(arm,runs[arm])
    return dict(name=scene['name'],runs=runs,contacts=contacts,reused=reuse)


def ablate(stage,lock):
    flex,initial=read(stage),base(stage)
    assert flex['weights']==lock and initial['weights']==lock['base']
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for g in pool.map(restrict,zip(flex['rows'],initial['rows'],strict=True)):
            rows.append(g)
            if len(rows)%16==0:
                print(stage,len(rows),flush=True)
    assert digest()==lock
    save(ROOT/('ablate_'+stage+'.json'),dict(weights=lock,rows=rows,summary=summary(rows)))
    if stage=='shift':
        before=read('ablate_blind')
        assert before['weights']==lock
        all_rows=before['rows']+rows
        save(ROOT/'ablation.json',dict(summary=summary(all_rows),
             p={k:sign_test(all_rows,k) for k in all_rows[0]['runs']}))


def alternative(job):
    g,side,profile,tight=job
    scene=g['scene']
    k=scene['decision']
    actor=Flex(forced=tight)
    actor.branch=(k,side,profile)
    r=trial(scene,actor)
    a=r['events'][k]
    b=g['runs']['reef']['events'][k]
    assert (a['a'],a['profile'])==(side,profile)
    assert all(a[t]==b[t] for t in ('obs','sweep','wall','t','joules'))
    return dict(name=r['name'],side=side,profile=profile,amplitude=a['amplitude'],end=r['end'],state=r['state'])


def diagnose(lock):
    archive=read('regress')
    assert archive['weights']==lock
    rows=archive['rows']
    todo=[g for g in rows if not g['runs']['reef']['passed']]
    cases={g['scene']['name']:[] for g in todo}
    jobs=((g,s,p,t) for g in todo if len(g['runs']['reef']['events'])>g['scene']['decision']
          for s in (3,4) for t in (True,False) for p in range(4 if t else 8))
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(alternative,jobs):
            runs=cases[r['name']]
            runs.append(r)
            if len(runs)==24:
                print(r['name'],sum(x['state']=='finish' for x in runs),flush=True)
    assert digest()==lock
    save(ROOT/'counterfactual.json',dict(weights=lock,cases=cases))


if __name__=='__main__':
    snap=read('lock')
    assert digest()==snap
    for stage in sys.argv[1:]:
        if stage=='regress':
            diagnose(snap)
        elif stage in ('blind','shift'):
            ablate(stage,snap)
        else:
            raise ValueError(stage)
