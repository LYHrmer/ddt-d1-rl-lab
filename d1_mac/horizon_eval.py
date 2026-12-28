"""Frozen from-rest policy comparisons and ablations on unseen friction ramps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .conditional_eval import summary as paired_summary
from .effect_cases import KEYS, audit
from .horizon_samples import (ROOT, Conditional, FOCUS, cases, historical, SEED,
                              prior_signatures, save)
from .test_phase import comparison


def evaluate_case(r, only=None):
    from .grip_horizon import Horizon
    counts = [[0]*4 for _ in range(2)]
    choices = []
    class Recorded(Horizon):
        def select(self,obs):
            p,k = super().select(obs)
            counts[p][k] += 1
            choices.append([p,k,*self.horizons])
            return p,k
    m,e = audit({k:r[k] for k in KEYS},Recorded,only=only)
    return dict(r,current=m,after=e,decisions=counts,choices=choices)


def validate(data,split):
    for c,r in zip(cases(split),data,strict=True):
        if any(r[k]!=v for k,v in c.items()):
            raise ValueError('Changed source '+c['name'])


def decision_stats(rows):
    def metrics(key):
        counts = np.sum([r[key] for r in rows],axis=0)
        total = int(counts.sum())
        return dict(counts=counts.tolist(),n=total,rear=int(counts[:,3].sum()),
                    rear_fraction=float(counts[:,3].sum()/max(total,1)))
    return dict(previous=metrics('prior'),current=metrics('decisions'))


def reference(c):
    counts = [[0]*4 for _ in range(2)]
    class Counted(Conditional):
        def select(self,obs):
            p,k = super().select(obs)
            counts[p][k] += 1
            return p,k
    m,e = audit(c,Counted)
    return dict(c,previous=m,before=e,prior=counts)


def history_bases():
    old = historical()
    for c in cases('history'):
        row = old[c['name']]
        yield dict(c,previous=row['current'],before=row['after'],prior=row['decisions'])


def groups(rows,independent):
    results = paired_summary(rows,independent)
    for g,d in results.items():
        d['allocation'] = decision_stats([r for r in rows if g=='all' or r['group']==g])
    if not independent:
        near = [r for r in rows if r['name'].startswith('near-CV64-')]
        hard = [r for r in rows if r['name'] not in FOCUS and not r['name'].startswith('near-CV64-')]
        for name,subset in (('near_cv64',near),('previous_failures',hard)):
            results[name] = comparison(subset,('previous','current'))
    return results


def run(work,stage,workers):
    work.mkdir(exist_ok=True,parents=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    out = work/'baseline.json'
    with ProcessPoolExecutor(workers) as pool:
        if stage=='baseline':
            sig = prior_signatures()
            rows = []
            for r in pool.map(reference,cases('blind')):
                rows.append(r)
                if len(rows)%32==0:
                    print('baseline',len(rows),flush=True)
            if sig!=prior_signatures():
                raise ValueError('Changed baseline')
            save(out,dict(weights=sig,rows=rows))
            return
        from .grip_horizon import signatures
        sig = signatures()
        if stage=='history':
            base = list(history_bases())
        else:
            data = json.loads(out.read_text())
            if data['weights']!=prior_signatures():
                raise ValueError('Stale reference')
            base = data['rows']
        validate(base,'history' if stage=='history' else 'blind')
        if stage=='ablation':
            data = json.loads((ROOT/'blind.json').read_text())
            if sig!=data['weights']:
                raise ValueError('Stale policy')
            validate(data['rows'],'blind')
            rows = [dict(name=r['name'],group=r['group'],current=r['current']) for r in data['rows']]
            for mode in ('short','medium','complete','no_balance'):
                for row,r in zip(rows,pool.map(partial(evaluate_case,only=mode),base),strict=True):
                    row[mode] = r['current']
                    row[mode+'_counts'] = r['decisions']
                if all(r[mode]==r['current'] for r in rows):
                    raise ValueError('Ablation inactive '+mode)
                print(mode,sum(r[mode]['passed'] for r in rows),flush=True)
            details = comparison(rows,('current','short','medium','complete','no_balance'))
            record = dict(common=details,rows=rows)
        else:
            rows = []
            for r in pool.map(evaluate_case,base):
                rows.append(r)
                if len(rows)%24==0:
                    print(stage,len(rows),flush=True)
            report = groups(rows,stage=='blind')
            record = dict(groups=report,rows=rows)
            if stage=='blind':
                record.update(seeds=[SEED+4,SEED+5],bootstrap=dict(seed=916707,replicates=5000))
            print(stage,[(report['all'][k]['passed'],report['all'][k]['active4'])
                         for k in ('previous','current')])
        if sig!=signatures():
            raise ValueError('Weights changed')
        save(ROOT/(stage+'.json'),dict(weights=sig,**record))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('stage',choices=('baseline','history','blind','ablation'))
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    run(args.work,args.stage,args.workers)
