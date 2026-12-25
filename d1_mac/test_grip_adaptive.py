"""Paired evaluation on the archive and fresh draws held back from calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_adaptive import Adaptive, ROOT, gain, load
from .grip_adaptive_train import HARD, archive, collect, inputs, previous, Predictive, road, run
from .grip_train import samples

SEED = 952037


def fresh():
    rng = np.random.default_rng(SEED)
    for group in ('fixed','speed'):
        for i,d in enumerate(samples(rng,40)):
            yield group,group+str(i),d,.60 if group=='fixed' else rng.uniform(.56,.66)
    dynamic = []
    for i,d in enumerate(samples(rng,24)):
        d.update(mu=rng.uniform(.70,.92),low=rng.uniform(.35,.45),offset=rng.uniform(-.15,.15))
        dynamic.append((str(i),d,.60 if i%2==0 else rng.uniform(.56,.66)))
    for mode in ('smooth','patch'):
        for i,d,cmd in dynamic:
            yield mode,mode+i,dict(d,mode=mode),cmd
    for i,d in enumerate(samples(rng,32)):
        yield 'wide','wide'+str(i),d,rng.uniform(.45,.8)


def policy(row,trace=None):
    _,index,d,cmd = row
    agent = Adaptive()
    metrics = run((d,cmd,load(),False),trace,controller=lambda _:agent,road=road(d),index=index,audit=True)
    metrics['interventions'] = int(agent.interventions)
    return metrics


def pair(row):
    return collect(row),policy(row)


def trace_hard(path):
    cases = archive()
    # Fixed development failures followed by the regression on fresh speeds.
    examples = [cases[k] for k in HARD]
    examples.append(next(row for row in fresh() if row[1]=='wide30'))
    path.mkdir(parents=True,exist_ok=True)
    with (path/'old.json').open('w') as a,(path/'new.json').open('w') as b:
        for row in examples:
            _,index,d,cmd = row
            before = run((d,cmd,previous(),False),a,controller=Predictive,road=road(d),index=index,audit=True)
            print(index, before, policy(row,b),flush=True)


def observation(row,out):
    group,index,d,cmd = row
    (old,a),new = out
    indices = np.where(a[:-2,0])[0]
    # Same baseline state stream for both forecasts, including failed episodes.
    stats = np.zeros((3,4))
    if indices.size:
        baseline = a[indices,3:5]
        target = .5*(a[indices+1,5:7]+a[indices+2,5:7])
        residual = np.einsum('ij,jk->ik',[inputs(a,j) for j in indices],load()[1])
        forecast = np.maximum(0.,baseline+residual[:,:2])
        sigma = np.maximum(0.,residual[:,2])
        errors = np.column_stack((np.ones_like(sigma),sigma,abs(baseline-target).mean(1),
                                  abs(forecast-target).mean(1)))
        np.add.at(stats,np.digitize(sigma,[50,80]),errors)
    return dict(index=index,group=group,domain=d,command=cmd,old=old,new=new,
                forecast_sums=stats.tolist())


def prediction(stats):
    n,sigma,old,new = stats
    if not n:
        return dict(n=0)
    return dict(n=int(n),expected_abs_error_N=sigma/n,old_mae_N=old/n,new_mae_N=new/n)


def paired(rows):
    out = dict(n=len(rows))
    if rows:
        out['lower_impulse'] = sum(r['new']['upward_Ns']<r['old']['upward_Ns'] for r in rows)
        for side in ('old','new'):
            out[side] = {k:float(np.mean([r[side][k] for r in rows])) for k in
                         ('upward_Ns','front_Ns','active_steps','peak_pitch_deg','speed_rmse_mps','seconds','batteryJ')}
            out[side]['rear_Ns'] = out[side]['upward_Ns']-out[side]['front_Ns']
            out[side]['active_total'] = sum(r[side]['active_steps'] for r in rows)
    return out


def summary(rows):
    matched = [r for r in rows if r['old']['passed'] and r['new']['passed']]
    triggered = [r for r in matched if r['new']['interventions']]
    stats = np.sum([r['forecast_sums'] for r in rows],axis=0)
    return dict(n=len(rows),interventions=sum(r['new']['interventions']>0 for r in rows),
                old=sum(r['old']['passed'] for r in rows),new=sum(r['new']['passed'] for r in rows),
                regressions=[r['index'] for r in rows if r['old']['passed'] and not r['new']['passed']],
                remaining=[r['index'] for r in rows if not r['new']['passed']],
                matched=paired(matched),matched_with_intervention=paired(triggered),
                forecast=prediction(stats.sum(0)),bins=[prediction(x) for x in stats])


def publish(out,history,held):
    by_group = {g:summary([r for r in held if r['group']==g]) for g in ('fixed','speed','smooth','patch','wide')}
    combined = dict(history=summary(history),fresh=summary([r for r in held if r['group']!='wide']),**by_group)
    print(json.dumps(combined,indent=2))
    report = dict(seed=SEED,baseline='e3f47f0',summary=combined,history=history,held=held)
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


class AdaptiveTests(unittest.TestCase):
    def test_reset(self):
        a = Adaptive()
        a.last_force = (3.,3.)
        a.uncertainty = a.adaptive_gain = 1.
        a.interventions = 17
        a.reset()
        self.assertEqual((a.last_force,a.uncertainty,a.adaptive_gain,a.interventions),((0.,0.),0.,0.,0))
        self.assertEqual(load()[1].shape,(38,3))

    def test_gate(self):
        stance = [0.,-.36,0.]*2
        self.assertEqual(gain(.58,.58,0.,stance,400.,100.),0.)
        w = [gain(c,.31,-.18,stance,270.,100.) for c in (.58,.59,.60)]
        self.assertTrue(0.<w[0]<w[1]<w[2]<1.)

    def test_replay(self):
        cases = archive()
        for k in HARD:
            a = policy(cases[k])
            self.assertTrue(a['passed'])
            self.assertEqual(a['wheel_edge_crossings'],16)
            self.assertGreater(a['interventions'],0)
            self.assertGreaterEqual(a['active_steps'],3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--trace',type=Path)
    p.add_argument('--trace-only',action='store_true')
    args = p.parse_args()
    if args.trace:
        trace_hard(args.trace)
    elif args.trace_only:
        p.error('--trace-only needs --trace DIR')
    if not args.trace_only:
        cases = archive()
        held = list(fresh())
        with ProcessPoolExecutor(args.workers) as pool:
            history = [observation(row,result) for row,result in zip(cases,pool.map(pair,cases),strict=True)]
            new = [observation(row,result) for row,result in zip(held,pool.map(pair,held),strict=True)]
        publish(args.out,history,new)


if __name__=='__main__':
    main()
