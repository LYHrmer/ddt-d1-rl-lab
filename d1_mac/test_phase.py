"""Evaluate a frozen Phase policy from rest, on previous trials or a new seed pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
from .grip_phase import Phase,contact,residual,policy,LIMIT,CAP
from .phase_cases import ROOT,SEED,history,independent,measure,wheel
from .phase_prediction import prepare,FIELDS,forecast,risk_model
from .select_phase import save
from .test_margin import report
from .test_axle import name

ARMS=('default','previous','wheel','current')
METRICS=('speed_rmse_mps','p95_mps','peak_error_mps','front_cap_ms','front_neg_ms',
         'rear_cap_ms','rear_neg_ms','peak_pitch_deg','upward_Ns','batteryJ')


def comparison(rows,arms=ARMS):
    common=[r for r in rows if all(r[k]['passed'] for k in arms)]
    info=dict(matched=len(common),n=len(rows))
    for k in arms:
        src=[r[k] for r in rows]
        good=[r for r in src if r['passed']]
        info[k]=dict(passed=len(good),fallen=sum(r['state']=='fallen' for r in src),
                     stalled=sum(r['state']=='stall' for r in src),
                     active4=sum(r['active_steps']==4 for r in good),
                     active=sum(r['active_steps'] for r in good),
                     all_rmse=float(np.mean([r['speed_rmse_mps'] for r in src])),
                     common={m:float(np.mean([r[k][m] for r in common])) for m in METRICS} if common else {})
    return info


def summary(rows):
    return dict(report(rows),comparison=comparison(rows),
                wheel_pair=report([dict(r,previous=r['wheel']) for r in rows]),
                decisions=sum(r['entry_risk'] is not None for r in rows),
                corrected=sum(r['mode']>0 for r in rows))


def evaluate(c,disable=None,trace_dir=None):
    result,actor=measure(c,Phase,disable=disable)
    if not actor.phase_steps and result!=c['wheel']:
        raise ValueError('Unaffected trajectory differs from wheel-only baseline '+name(c))
    if trace_dir:
        # Score the predictor on uncorrected motion, so rescuing an episode
        # cannot turn a correct warning into an apparent false positive.
        trace=actor.audit_trace
        if actor.phase_steps:
            ref,trace=wheel(c)
            if ref['wheel']!=c['wheel']:raise ValueError('Changed reference '+name(c))
        np.save(trace_dir/(name(c)+'.npy'),np.asarray(trace))
    return dict(c,current=result,mode=actor.selected_mode,peak_risk=actor.peak_prediction,
                entry_risk=actor.entry_risk,interventions=actor.phase_steps)


def fingerprint():
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in ('policy.json','risk.json')}


def ablate(pool):
    base=json.loads((ROOT/'blind.json').read_text())
    assert base['weights']==fingerprint()
    rows=base['rows']
    choices=('posture','drive','contact','prediction')
    for k in choices:
        # The reactive fallback changes trigger time. Other ablations only
        # affect trajectories on which an action was selected.
        enabled=[r for r in rows if k=='prediction' or r['mode']]
        tested=iter(pool.map(partial(evaluate,disable=k),enabled))
        for r in rows:
            r[k]=(next(tested) if k=='prediction' or r['mode'] else r)['current']
        print('without',k,sum(r[k]['passed'] for r in rows),flush=True)
    arms=('wheel','current')+choices
    info=dict(cases=list(map(name,rows)),weights=fingerprint(),all=comparison(rows,arms),
              outcomes=[{k:[r[k][m] for m in ('state','active_steps','speed_rmse_mps')] for k in choices} for r in rows])
    for g in ('fresh','moving'):
        info[g]=comparison([r for r in rows if r['group']==g],arms)
    save(ROOT/'ablation.json',info)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('archive','blind','ablation'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    policy()
    digest=fingerprint()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.split=='ablation':return ablate(pool)
        archive=a.split=='archive'
        src=list(history() if archive else independent())
        rows=json.loads((a.work/('wheel.json' if archive else 'reference.json')).read_text())
        assert all(all(r[k]==v for k,v in c.items()) for r,c in zip(rows,src,strict=True))
        assert len({json.dumps(r['domain'],sort_keys=True) for r in rows})==len(rows)
        order=sorted(range(len(rows)),key=lambda i:(rows[i]['previous']['passed'],not rows[i]['default']['passed']))
        run=partial(evaluate,trace_dir=None if archive else a.work)
        for n,(i,r) in enumerate(zip(order,pool.map(run,(rows[i] for i in order)),strict=True)):
            rows[i]=r
            if n%100==99:print(a.split,n+1,flush=True)
        assert digest==fingerprint()
        groups={'all':summary(rows)}
        for key in dict.fromkeys(c['group'] for c in rows):
            groups[key]=summary([c for c in rows if c['group']==key])
        if archive:
            losses=[r for r in rows if r['default']['passed'] and not r['previous']['passed']]
            groups['prior_losses']=summary(losses)
            groups['prior_moving_losses']=summary([r for r in losses if r['group']=='moving'])
        data=dict(reference='eb06ba8',weights=digest,groups=groups,rows=rows)
        if not archive:data['seeds']=[SEED,SEED+1]
        save(ROOT/(a.split+'.json'),data)
        print(a.split,{g:[(s['comparison'][k]['passed'],s['comparison'][k]['active4']) for k in ARMS]
                       for g,s in groups.items()},flush=True)


class PhaseTests(unittest.TestCase):
    def test_release(self):
        self.assertEqual(contact(1.,0.),0.)
        self.assertLess(contact(0.,300.),1.)
        self.assertGreater(contact(.3,300.),.3)
        w=LIMIT.copy()
        u=np.zeros(6)
        f=lambda c:residual(w,u,c,.5,.1,.25,.2)
        np.testing.assert_array_equal(f((0.,0.)),0.)
        np.testing.assert_array_equal(f((1.,0.))[3:],0.)
        np.testing.assert_array_equal(f((0.,1.))[:3],0.)

    def test_signed_room_and_decoupling(self):
        for sign in (1.,-1.):
            u=sign*CAP*.99
            w=LIMIT*sign
            cmd=residual(w,u,(1.,1.),.4,.1,.2,1.)
            self.assertTrue((abs(u[[2,5]]+cmd[[2,5]])<=5.+1e-12).all())
            def act(err,pitch,omit):
                return residual(w,u,(.85,.65),err,.1,pitch,.4,omit)
            np.testing.assert_array_equal(act(.6,.1,'drive'),act(-.6,.1,'drive'))
            np.testing.assert_array_equal(act(.6,.1,'posture'),act(.6,-.4,'posture'))
            self.assertAlmostEqual(sum(act(.6,.1,'drive')[[2,5]]),0.)

    def test_future_labels(self):
        z=np.zeros((17,17))
        z[:,1]=.3
        z[:5,3]=.9
        x,y=prepare(z)
        self.assertEqual(x.shape,(1,len(FIELDS)))
        np.testing.assert_array_equal(y,[[False,False]])
        z[10:,1]=.0
        z[-3:,3]=-.47
        x2,y=prepare(z)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(y,[[True,True]])
        self.assertTrue(all(0.<=p<=1. for p in forecast(x[0],risk_model())))

    def test_frozen(self):
        for key in ('archive','blind','ablation'):
            if not (ROOT/(key+'.json')).exists():continue
            data=json.loads((ROOT/(key+'.json')).read_text())
            self.assertEqual(data['weights'],fingerprint())
            for r in data.get('rows',[]):
                self.assertEqual(bool(r['mode']),bool(r['interventions']))
                if not r['mode']:self.assertEqual(r['current'],r['wheel'])

    def test_reset(self):
        a=Phase()
        self.assertEqual(a.margin_omit,'legs')
        a.phase_decided=True
        a.phase_mode=1
        a.phase_steps=8
        a.phase_filter[:]=.3
        a.contact_phase=(1.,.8)
        a.reset()
        self.assertFalse(a.phase_decided)
        self.assertEqual(a.phase_mode,0)
        self.assertEqual(a.phase_steps,0)
        self.assertEqual(a.contact_phase,(0.,0.))
        np.testing.assert_array_equal(a.phase_filter,0.)

    def test_independent_cases(self):
        def keys(rows):
            return {json.dumps(r['domain'],sort_keys=True) for r in rows}
        unseen=keys(independent())
        self.assertEqual(len(unseen),384)
        self.assertFalse(unseen.intersection(keys(history())))


if __name__=='__main__':main()
