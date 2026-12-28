"""Paired held-out rollouts and frozen ablations for the conditional drive head."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from .conditional_actions import ROOT, PREVIOUS
from .conditional_samples import cases, SPLITS
from .grip_split_value import BalancedValue, balanced_signatures
from .effect_cases import audit, KEYS
from .test_phase import comparison
from .test_split_value import contrast
from .select_phase import save


def references(c):
    m, e = audit(c, BalancedValue)
    return dict(c, previous=m, before=e)


def trial(r, disable=None):
    from .grip_conditional import Conditional
    counts = [[0]*4 for _ in range(2)]
    class Logged(Conditional):
        def select(self, obs):
            pose, k = super().select(obs)
            counts[pose][k] += 1
            return pose,k
    if disable=='calibration':
        from .grip_conditional import DEFAULT
        kwargs = dict(params=DEFAULT)
    else:
        kwargs = dict(disable=disable)
    m, e = audit({k:r[k] for k in KEYS}, Logged, **kwargs)
    if disable=='symmetric' and any(sum(row[2:]) for row in counts):
        raise ValueError('Disabled bias was applied')
    return dict(r, current=m, after=e, decisions=counts)


def summary(rows,independent):
    result = {}
    for group in ('all','fresh','moving'):
        data = [r for r in rows if group=='all' or r['group']==group]
        if data:
            result[group] = contrast(data,independent)
            result[group]['decisions'] = [[sum(r['decisions'][p][k] for r in data)
                                           for k in range(4)] for p in range(2)]
    return result


def check(rows, split):
    for r, c in zip(rows,cases(split),strict=True):
        if any(r[k]!=v for k,v in c.items()):
            raise ValueError('Changed input '+c['name'])


def evaluate(work, stage, workers):
    work.mkdir(exist_ok=True,parents=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    reference = work/'reference.json'
    with ProcessPoolExecutor(workers) as pool:
        if stage=='baseline':
            sig = balanced_signatures()
            records = []
            for r in pool.map(references, cases('blind')):
                records.append(r)
                if len(records)%32==0:
                    print('Reference',len(records),flush=True)
            if balanced_signatures()!=sig:
                raise ValueError('Stale reference')
            save(reference,dict(weights=sig,rows=records))
            return
        from .grip_conditional import signatures
        sig = signatures()
        if stage=='archive':
            prior = json.loads((PREVIOUS/'confirmation.json').read_text())
            if prior['weights']['balanced']!=balanced_signatures():
                raise ValueError('Changed archive')
            old = {r['name']:r for r in prior['rows']}
            inputs = [dict(c,previous=old[c['name']]['balanced'],before=old[c['name']]['events']['balanced'])
                      for c in cases('archive')]
        else:
            d = json.loads(reference.read_text())
            if d['weights']!=balanced_signatures():
                raise ValueError('Changed reference')
            inputs = d['rows']
        check(inputs,'archive' if stage=='archive' else 'blind')
        if stage=='calibration':
            # Evaluate the initial action selector without episodic tuning.
            # Use the exact same frozen short-window value heads.
            data = json.loads((ROOT/'blind.json').read_text())
            check(data['rows'],'blind')
            if data['weights']!=sig:
                raise ValueError('Changed policy')
            rows = []
            raw = pool.map(partial(trial,disable='calibration'),inputs)
            for r,b in zip(data['rows'],raw,strict=True):
                rows.append(dict(name=r['name'],previous=r['previous'],current=r['current'],
                                 uncalibrated=b['current'],decisions=b['decisions']))
            header = comparison(rows,('previous','current','uncalibrated'))
            result = dict(weights=sig,common=header,rows=rows)
            print('Uncalibrated',header['uncalibrated']['passed'],flush=True)
        elif stage=='ablation':
            data = json.loads((ROOT/'blind.json').read_text())
            if data['weights']!=sig:
                raise ValueError('Changed policy')
            check(data['rows'],'blind')
            rows = [dict(name=r['name'],group=r['group'],current=r['current']) for r in data['rows']]
            for mode in ('marginal','symmetric'):
                for r,b in zip(rows,pool.map(partial(trial,disable=mode),inputs),strict=True):
                    r[mode] = b['current']
                    r[mode+'_decisions'] = b['decisions']
                if all(r[mode]==r['current'] for r in rows):
                    raise ValueError('Inactive ablation: '+mode)
                print(mode, sum(r[mode]['passed'] for r in rows),flush=True)
            header = comparison(rows,('current','marginal','symmetric'))
            result = dict(weights=sig,common=header,rows=rows)
        else:
            rows = []
            for r in pool.map(trial,inputs):
                rows.append(r)
                if len(rows)%32==0:
                    print(stage,len(rows),flush=True)
            result = dict(weights=sig,reference=balanced_signatures(),rows=rows,
                          groups=summary(rows,stage=='blind'))
            if stage=='blind':
                seed = SPLITS['blind'][0]
                result.update(seeds=[seed,seed+1],bootstrap=dict(seed=916707,replicates=5000))
            for name,m in result['groups'].items():
                print(name,[(m[k]['passed'],m[k]['active4']) for k in ('previous','current')])
        if sig!=signatures():
            raise ValueError('Changed policy during test')
        save(ROOT/(stage+'.json'),result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stage',choices=('baseline','archive','blind','ablation','calibration'))
    p.add_argument('--workers',type=int,default=5)
    args = p.parse_args()
    evaluate(args.work,args.stage,args.workers)
