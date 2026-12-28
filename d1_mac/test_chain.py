"""Motor safety, trajectory targets, policy replay and held-out Chain accounting."""
import json
import unittest
import numpy as np

from .chain_cases import cases, archive, FOCUS
from .chain_drive import ACTIONS
from .chain_eval import (check_splits, read, groups, evaluate, ARMS, DISABLE, ablation)
from .chain_samples import Explore, rollout
from .fit_chain import transitions, GAMMA
from .grip_chain import Chain, ROOT, model, predict, signatures, validate, OBS
from .step_env import split_wheel_drive, Plant, scene


class MotorTests(unittest.TestCase):
    def test_split_bounds_and_sum_per_side(self):
        rng=np.random.default_rng(58)
        cap=np.full(16,4.)
        for i in range(200):
            share=rng.random()
            x=rng.uniform(-4.,4.,16)
            if i%2:
                x[3::4]=abs(x[3::4])
            before=x.copy()
            moved=split_wheel_drive(x,share,cap)
            self.assertTrue((abs(x)<=cap).all())
            self.assertAlmostEqual(moved,abs(x[3]-before[3])+abs(x[7]-before[7]))
            for j in (3,7):
                a,b=before[j],before[j+8]
                self.assertAlmostEqual(a+b,x[j]+x[j+8])
                if min(a,b)<0.:
                    self.assertEqual((a,b),(x[j],x[j+8]))
                else:
                    self.assertAlmostEqual(x[j],np.clip((a+b)*share,max(0.,a+b-4.),4.))
            for j in (0,1,2):
                np.testing.assert_array_equal(x[j::4],before[j::4])
        for f in (-.01,1.01,np.nan):
            with self.assertRaises(ValueError):
                split_wheel_drive(x,f,cap)

    def test_drive_and_rate_queue(self):
        p=Plant(scene(False))
        for new,old in ((.28,None),(.72,.28),(None,.72),(None,None)):
            p.advance(.25,np.zeros(6),drive_share=new)
            self.assertEqual(p.pending_share,new)
            self.assertEqual(p.applied_share,old)
            if old is None:
                self.assertEqual(p.transferred,0.)
        p.advance(.2,np.zeros(6),drive_share=.7)
        p.reset(0.)
        self.assertIsNone(p.pending_share)
        self.assertIsNone(p.applied_share)

    def test_three_steps_never_cross_reset(self):
        def episode(n):
            row=dict(action=0,distance=1.,error=0.,reverse=0.,peak=0.,edge=0.,rear=0.,
                     front=0.,braking=0.,opposed=0.,lifts=0,complete=True,front_target=1.)
            return dict(rows=[dict(row,obs=[i]) for i in range(n)],state='stall',active=0)
        x,a,one,nstep,nxt,discount,j,complete=transitions([episode(4),episode(1)])
        np.testing.assert_allclose(discount,[GAMMA**3,0.,0.,0.,0.])
        self.assertEqual(nxt[0,0],3)
        self.assertAlmostEqual(nstep[0],.85*(1+GAMMA+GAMMA**2))
        self.assertAlmostEqual(nstep[1],.85*(1+GAMMA+GAMMA**2)-4*GAMMA**2)
        self.assertAlmostEqual(nstep[3],nstep[4])
        self.assertAlmostEqual(one[-1],.85-4)

    def test_no_motor_action_matches_parent(self):
        for c in list(cases('hard'))[:2]:
            r=rollout(c,Explore(0,0))
            ref=archive()[c['name']]['current']
            self.assertEqual(r['state'],ref['state'])
            self.assertAlmostEqual(r['edge'],ref['upward_Ns'])
            self.assertEqual(r['active'],ref['active_steps'])
            self.assertTrue(r['rows'])
            self.assertTrue(all(s['transfer']==0. for s in r['rows']))

    def test_splits(self):
        self.assertEqual(check_splits(),680)
        self.assertEqual([c['name'] for c in cases('hard')][:2],list(FOCUS))
        self.assertTrue(set(OBS).isdisjoint(('name','mu','domain','state','front_target','seed')))


class ChainTests(unittest.TestCase):
    def test_metadata(self):
        d=json.loads((ROOT/'policy.json').read_text())
        validate(d)
        for bad in (dict(period=1),dict(nstep=1),dict(base={}),dict(nets=[]),
                    dict(actions=[]),dict(scale=[0.]*len(OBS))):
            with self.assertRaises(ValueError):
                validate(dict(d,**bad))
        q,one,j=predict(model(),np.zeros(len(OBS)))
        self.assertEqual(q.shape,one.shape)
        self.assertEqual(q.shape,(len(ACTIONS),))
        self.assertTrue(np.all(j>=0.))
        with self.assertRaises(ValueError):
            Chain(disable='unknown')

    def test_deployment_matches_training_and_frozen_tests(self):
        for r in read('hard')[:2]:
            c=next(c for c in cases('hard') if c['name']==r['name'])
            check=evaluate(c)
            for k,v in check.items():
                self.assertEqual(v,r[k],k)
            s=rollout(c,Chain())
            self.assertEqual(s['state'],r['current']['state'])
            self.assertAlmostEqual(sum(t['transfer'] for t in s['rows']),r['transfer'])
            for t,choice,forecast in zip(s['rows'],r['choices'],r['forecasts'],strict=True):
                self.assertEqual([t['action'],t['value'],t['predicted']],choice[2:5])
                self.assertEqual([t['tick'],t['complete']],[forecast[0],forecast[-1]])
                self.assertAlmostEqual(t['front_target'],forecast[2])
            removed=evaluate(c,'torque')
            self.assertEqual(removed['transfer'],0.)
            self.assertEqual(removed['requested'],0)

    def test_validation_and_pooled_accounting(self):
        d=json.loads((ROOT/'training.json').read_text())
        val=d['validation'][d['selected']]
        self.assertEqual([r['name'] for r in val['rows']],[c['name'] for c in cases('validation')])
        self.assertEqual(val['params'],model()['params'])
        rows=read('blind')+read('confirm')
        pooled=json.loads((ROOT/'pooled.json').read_text())
        self.assertEqual(pooled['weights'],signatures())
        self.assertEqual(groups(rows),pooled['groups'])
        s=pooled['groups']['all']
        self.assertEqual(s['n'],384)
        self.assertTrue(0<s['gates']['moved']<=s['gates']['requested'])
        self.assertGreater(s['gates']['transfer'],0.)
        self.assertEqual(sum(s['gates']['counts']),sum(len(r['choices']) for r in rows))
        for k in ARMS:
            self.assertEqual(s[k]['active4'],sum(r[k]['passed'] and r[k]['active_steps']==4 for r in rows))
        self.assertEqual(s['matched'],s['paired']['rear']['n'])

    def test_interventions(self):
        d=json.loads((ROOT/'ablation.json').read_text())
        self.assertEqual(d['weights'],signatures())
        for a,b in zip(d['rows'],read('blind'),strict=True):
            self.assertEqual(a['name'],b['name'])
            self.assertEqual(a['current'],b['current'])
            self.assertEqual(a['forces']['current'],b['new_force'])
        self.assertEqual(ablation(d['rows'],DISABLE),d['common'])

    def test_matched_action_probes(self):
        from .chain_probe import targets, summarize
        d=json.loads((ROOT/'probe.json').read_text())
        self.assertEqual(d['weights'],signatures())
        self.assertEqual(d['summary'],summarize(d['rows']))
        for r,(c,index) in zip(d['rows'],targets(),strict=True):
            self.assertEqual(r['name'],c['name'])
            q,_,j=predict(model(),r['obs'])
            for t,k in zip(r['branches'],range(len(ACTIONS)),strict=True):
                self.assertEqual((t['name'],t['action'],t['index']),(r['name'],k,index))
                self.assertEqual(t['tick'],r['branches'][0]['tick'])
                self.assertAlmostEqual(t['predicted'],j[k])
                self.assertAlmostEqual(t['q'],q[k])


if __name__=='__main__':
    unittest.main()
