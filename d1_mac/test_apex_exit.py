"""Check attribution and the second sealed study without changing either policy."""
import unittest
import numpy as np
from .apex_eval import check,read
from .apex_exit_course import samples,SEEDS
from .apex_course import SEEDS as prior,courses
from .apex_exit_eval import digest,ARMS,TESTS,stats,simulate
from .apex_exit import Handoff
from .span_stop import stopped
from .span_review import missed
from .test_vault_sensor import SensorLog
from .test_apex_sensor import deployment,fixture
from .flux_trial import demo

class Attribution(unittest.TestCase):
    def test_sensors(self):
        check()
        self.assertEqual(digest(),read('exit_lock'))
        term=read('exit_actor')
        for s in (demo(),fixture([.11,.11]),fixture([.11,.20])):
            bus=SensorLog()
            devices=[]
            def attach(world,actor,first):
                if first:devices.extend([world.p.scale.copy(),world.p.limits.copy()])
            r=bus.collect(lambda:simulate(s,'handoff',attach))
            net=deployment()
            net['apex']['terminal']=term
            actor=Handoff(net,s['speed'],'handoff')
            bus.native(actor,*devices)
            self.assertEqual(actor.events,r['actions'])
            self.assertEqual(actor.decisions,r['decisions'])

    def test_authority(self):
        check()
        rows=read('authority')['rows']
        originals=read('test')['rows']+read('stress')['rows']
        self.assertEqual(len(rows),224)
        for row,orig in zip(rows,originals,strict=True):
            r=orig['runs']['apex']
            self.assertEqual(row['runs']['apex'],r)
            self.assertIn(r['steps']-row['audit']['ticks'],(0,1))
            n,cut,partial,used,one,five=np.array(row['audit']['counts'])
            self.assertTrue(np.all((cut+partial<=n)&(five<=one)&(one<=used)&(used<=n-cut)))
        misses=[r['scene']['name'] for r in originals if missed(r['runs']['apex'])]
        self.assertEqual(misses,[r['name'] for r in read('misses')['rows']])

    def test_disjoint(self):
        self.assertFalse(set(SEEDS.values())&set(prior.values()))
        seen=set()
        for make in (courses,samples):
            for name in ('train','dev','stop_dev',*TESTS):
                for s in make(name):
                    k=(s['noise'],s['sequence'][0]['x'])
                    self.assertNotIn(k,seen)
                    seen.add(k)
        self.assertEqual([r['name'] for r in read('exit_train')['rows']],[s['name'] for s in samples('train')])
        self.assertEqual(read('exit_actor')['radius'],read('exit_dev')['selected']['radius'])

    def test_scores(self):
        lock=digest()
        combined=[]
        for key in TESTS:
            data=read('exit_'+key)
            self.assertEqual(data['lock'],lock)
            self.assertEqual([r['scene'] for r in data['rows']],list(samples(key)))
            for row in data['rows']:self.assertEqual(list(row['runs']),list(ARMS))
            for arm in ARMS:
                if key in ('pair_stop','brake'):
                    n=sum(stopped(r,arm,key=='pair_stop') for r in data['rows'])
                    self.assertEqual(n,data['stats'][arm]['strictStop'])
                else:
                    for row in data['rows']:
                        r=row['runs'][arm]
                        ok=r['state']=='finish' and abs(r['end']['y'])<.29 and not r['contacts'] and all(
                             v['speed'] is not None and v['speed']>=1.8 and v['air']>100 and v['over']
                             and v['airAtCentre'] and v['gap']>0. for v in r['rails'])
                        self.assertEqual(ok,r['fast'])
            if key in ('test','stress'):combined.extend(data['rows'])
        self.assertEqual(len(combined),224)
        d=stats(combined)
        p=0.
        for i,k in enumerate(sorted(ARMS[1:],key=lambda k:d[k]['p'])):
            p=max(p,min(1.,(len(ARMS)-i-1)*d[k]['p']))
            d[k]['holm']=p
        self.assertEqual(d,read('exit_summary')['all'])
