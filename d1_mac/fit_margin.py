"""Offline residual choice from old braking returns, prior to held-out evaluation."""
import argparse
import json
from pathlib import Path
from .grip_margin import FEATURES, VERSION, choose
from .fit_axle import fit
from .test_margin import name, report, save, write


def response(a,b,weight):
    """Prioritize recovery, avoid breaking a prior success and credit full lift."""
    if not a['passed']:
        return weight*(105.+5*b['active_steps']+18*(b['active_steps']==4)) if b['passed'] else 0.
    if not b['passed']:return -186.
    def quality(r):
        n=r['active_steps']
        cap=sum(r[k] for k in ('front_abs_ms','rear_abs_ms'))
        near=sum(r[k] for k in ('front_near_ms','front_neg_near_ms','rear_near_ms','rear_neg_near_ms'))
        return (9*n+14*(n==4)-268*r['speed_rmse_mps']-85*r['p95_mps']-8*r['peak_error_mps']
                -.22*r['peak_pitch_deg']-.021*r['upward_Ns']-.023*cap-.005*near
                +.9*(r['front_gap']+r['rear_gap']))
    return quality(b)-quality(a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    work=p.parse_args().work
    cases=json.loads((work/'archive-previous.json').read_text())
    actions=json.loads((work/'screen.json').read_text())
    options=[json.loads((work/f'finalist{i}.json').read_text()) for i in range(3)]
    arms=[actions[r['epoch']]['action'] if 'rank' not in r else r['action'] for r in options]
    sources=[[r['epoch'],r.get('rank',0)] for r in options]
    trials=[]
    entries=[]
    rewards=[]
    for c,*variants in zip(cases,*[r['rows'] for r in options],strict=True):
        x=variants[0]['entry']
        assert all(r['entry']==x for r in variants)
        runs=[c['previous']]+[v['metrics'] for v in variants]
        if x is None:assert all(r==runs[0] for r in runs)
        # Oversample the recurring stall and fall cohort, only during fitting.
        weight=3. if c['batch']=='blind' else 1.
        trials.append(runs)
        entries.append(x)
        rewards.append([response(runs[0],r,weight) for r in runs])

    def rollout(tree):
        rows=[]
        for c,x,s in zip(cases,entries,trials,strict=True):
            k=choose(tree,x) if x is not None else 0
            rows.append(dict(c,current=s[k],mode=k))
        return rows

    models=[]
    for d in (1,2,3):
        score,tree=fit(entries,rewards,d,min_leaf=14,penalty=32.,features=FEATURES)
        rows=rollout(tree)
        g=report(rows)
        m=g['current']
        print(d,round(score,2),m['passed'],len(g['fixed']),len(g['lost']),m['active4'],
              m['speed_rmse_mps'],[rows[i]['current']['state'] for i in (454,460)],flush=True)
        models.append(dict(depth=d,tree=tree,score=score,metrics=g))
    best=max(models,key=lambda r:r['score'])
    rows=rollout(best['tree'])
    records=[dict(case=name(c),entry=x,returns=r,mode=c['mode'])
             for c,x,r in zip(rows,entries,rewards,strict=True)]
    write('guard.json',dict(records=records,models=models,
          constant=[report(rollout(dict(mode=i))) for i in (1,2,3)]))
    write('policy.json',dict(version=VERSION,features=FEATURES,action=arms,sources=sources,tree=best['tree']))
    save('archive',rows)

if __name__=='__main__':main()
