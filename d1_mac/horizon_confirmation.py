"""Second held-out comparison after the initial policy's active-lift regression."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .grip_horizon import Horizon, active_choice, signatures, ROOT
from .horizon_samples import SEED, Conditional, cases, fresh, save
from .test_phase import comparison
from .train_feedback import measure
from .phase_diagnostics import compare
from .settle_diagnostics import paired

ARMS = ('previous','main','active')
CONFIRM_SEED = SEED+6


def routes():
    used = {json.dumps(c['domain'],sort_keys=True) for g in ('history','near','extra','validation','blind')
            for c in cases(g)}
    for c in fresh(CONFIRM_SEED,n=96):
        key = json.dumps(c['domain'],sort_keys=True)
        if key in used:
            raise ValueError('Duplicate confirmation run')
        used.add(key)
        name = ('MV' if c['group']=='moving' else 'ML')+str(c['index'])
        yield dict(c,batch='confirm',name=name)


def run(c):
    row = dict(c,decisions={})
    for arm in ARMS:
        params = dict(params=active_choice()[1]) if arm=='active' else {}
        row[arm],a = measure(c,Conditional if arm=='previous' else Horizon,**params)
        row['decisions'][arm] = a.counts
    return row


def report(rows,arms=ARMS):
    groups = {}
    for g in ('all','fresh','moving'):
        subset = [r for r in rows if g=='all' or r['group']==g]
        data = comparison(subset,arms)
        for arm in arms:
            decision = np.sum([r['decisions'][arm] for r in subset],axis=(0,1))
            data[arm]['counts'] = decision.tolist()
            data[arm]['rear'] = float(decision[3]/decision.sum())
        for arm in arms[1:]:
            matches = [r for r in subset if r['previous']['passed'] and r[arm]['passed']]
            metrics = compare([dict(previous=r['previous'],current=r[arm]) for r in subset],'previous')
            for k in ('upward_Ns','peak_pitch_deg','speed_rmse_mps'):
                metrics[k] = paired([[r['previous'][k],r[arm][k]] for r in matches])
            data[arm]['vs_prior'] = metrics
        groups[g] = data
    return groups


def pooled():
    """Descriptive totals for the two policies frozen before both studies."""
    blind,confirmation = [json.loads((ROOT/(key+'.json')).read_text())
                          for key in ('blind','confirmation')]
    if blind['weights']!=signatures() or confirmation['weights']!=signatures():
        raise ValueError('Policy mismatch between batches')
    rows=[]
    for study,source in ((blind,cases('blind')),(confirmation,routes())):
        for r,c in zip(study['rows'],source,strict=True):
            if any(r[k]!=v for k,v in c.items()):
                raise ValueError('Unmatched case '+c['name'])
            if study is blind:
                r=dict(r,main=r['current'],decisions=dict(previous=r['prior'],main=r['decisions']))
            rows.append(r)
    return dict(weights=signatures(),groups=report(rows,('previous','main')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--pool-only',action='store_true')
    args=p.parse_args()
    if args.pool_only:
        save(ROOT/'pooled.json',pooled())
        raise SystemExit
    sig=signatures()
    index,params=active_choice()
    print('Active candidate',index,flush=True)
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(run,routes()):
            rows.append(r)
            if len(rows)%24==0:
                print(len(rows),flush=True)
    if sig!=signatures():
        raise ValueError('Model changed')
    data=report(rows)
    save(ROOT/'confirmation.json',dict(weights=sig,index=index,params=params,
        seeds=[CONFIRM_SEED,CONFIRM_SEED+1],groups=data,rows=rows))
    save(ROOT/'pooled.json',pooled())
    print([(data['all'][k]['passed'],data['all'][k]['active4']) for k in ARMS])
