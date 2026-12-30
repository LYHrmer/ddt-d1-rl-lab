"""Cross-entropy search over constrained motor feedback. Uses only route training seeds."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .vista_course import courses
from .vista_train import initial,episode
from .vista_data import ROOT,save
import os


def sample(job):
    s,profile=job
    net=dict(initial(),profile=profile)
    r=episode(s,net,force=lambda *_:-1.)
    return {k:r[k] for k in ('ok','n','state','reason','energy','gap','cost')}


def optimize(pool):
    rng=np.random.default_rng(43815677)
    suite=list(courses('route'))
    original=np.array([1.]*7+[0.,0.])
    mu=np.array([.92,.93,.93,.90,.79,.80,.65,.2,0.])
    scale=np.array([.08,.09,.08,.08,.32,.32,.32,.30,.085])
    low=np.array([.79]*4+[0.,0.,.05,-.2,-.16])
    high=np.array([1.03]*4+[1.15,1.15,1.15,.85,.14])
    records=[]
    for iteration in range(3):
        scenes=suite[iteration*16:(iteration+1)*16] if iteration<2 else suite[32:80]
        params=[original,mu]
        if iteration==2:params.extend([np.array(g['champion']) for g in records])
        else:
            for diff in rng.normal(size=(4,len(mu)))*scale:
                params.extend([np.clip(mu+diff,low,high),np.clip(mu-diff,low,high)])
        jobs=[(s,p.tolist()) for p in params for s in scenes]
        results=iter(pool.map(sample,jobs))
        ranking=[]
        for p in params:
            group=[next(results) for _ in scenes]
            if not ranking:base=group
            energies=[g['energy']/r['energy']-1 for g,r in zip(group,base) if g['ok'] and r['ok']]
            saving=-float(np.mean(energies)) if energies else 0.
            ok=sum(g['ok'] for g in group)
            harm=sum(g['state'] in ('collision','fallen') for g in group)
            score=ok-.65*harm+len(group)*1.25*saving+.05*sum(g['n'] for g in group)
            ranking.append(dict(profile=p.tolist(),score=score,ok=ok,harm=harm,saving=saving,runs=group))
            print(iteration,len(ranking),ok,harm,round(saving*100,2),flush=True)
        ranking.sort(key=lambda r:-r['score'])
        elite=[r['profile'] for r in ranking[:3]]
        mu=np.mean(elite,axis=0)
        scale*=.62
        records.append(dict(iteration=iteration,scenes=[s['name'] for s in scenes],ranking=ranking,champion=elite[0]))
        save('motor_search',records)


if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed study')
    with ProcessPoolExecutor(int(os.environ.get('D1_MOTOR_WORKERS','3'))) as pool:optimize(pool)
