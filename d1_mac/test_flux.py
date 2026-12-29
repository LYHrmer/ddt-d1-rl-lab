"""Frozen checkpoints, dataset isolation and full per-rail acceptance checks."""
import hashlib,json,math,unittest
from pathlib import Path
from collections import Counter
import numpy as np
from .flux_eval import digest,read,prior,ARMS,describe
from . import flux_fit as first,flux_adapt as second,flux_fork as fork
from .flux_course import courses,SIZES
from .flux_trial import demo
from .flux_policy import ROOT,init


class FluxTest(unittest.TestCase):
    def test_seals(self):
        self.assertEqual(read('lock'),digest())
        for name in ['test','stress','fork','audit','replay','regression']:
            self.assertEqual(read(name)['lock'],digest(),name)
        self.assertEqual(hashlib.sha256(Path(fork.__file__).read_bytes()).hexdigest(),read('fork')['protocol'])

    def test_disjoint(self):
        seen=set()
        def unique(scene):
            key=json.dumps(scene['sequence'],sort_keys=True)
            self.assertNotIn(key,seen)
            seen.add(key)
        for name in ('test','stress','moving'):
            for g in prior(name)['rows']:unique(g['scene'])
        for split,n in SIZES.items():
            rows=list(courses(split))
            self.assertEqual(n,len(rows))
            self.assertEqual(set(Counter(g['group'] for g in rows).values()),{n//4})
            for row in rows:unique(row)
            if split in ('test','stress'):
                self.assertEqual(rows,[g['scene'] for g in read(split)['rows']])
        unique(demo())
        for scene in fork.scenes():unique(scene)

    def test_training(self):
        records=read('training')
        checkpoints=read('candidates')
        self.assertEqual(len(records),first.ROUNDS*2)
        for seed in first.SEEDS:
            rng=np.random.default_rng(seed)
            hard=set()
            w=init()
            selected=[c for c in checkpoints if c['seed']==seed]
            for i,event in enumerate(r for r in records if r['seed']==seed):
                if i%6==0:np.testing.assert_allclose(w,selected[i//6]['w'],atol=1e-12,rtol=0)
                ids,z=first.draw(rng,i,hard)
                self.assertEqual(ids,event['ids'])
                self.assertEqual(i,event['epoch'])
                for j,(a,b) in zip(ids,event['scores'],strict=True):
                    if not (a[1] and b[1]):hard.add(j)
                w=first.update(i,w,z,event['scores'])
            np.testing.assert_allclose(w,selected[-1]['w'],atol=1e-12,rtol=0)
        adapt=read('adapt')
        leader=max((c for c in checkpoints if c['epoch']),key=lambda c:c['quality'])
        self.assertEqual(adapt['parent']['w'],leader['w'])
        self.assertEqual(len(adapt['log']),second.COUNT)
        rng=np.random.default_rng(second.SEED)
        w=np.zeros(second.WIDTH)
        for i,event in enumerate(adapt['log']):
            if i%4==0:np.testing.assert_allclose(w,adapt['candidates'][i//4]['w'],atol=1e-12,rtol=0)
            self.assertEqual(second.batch(rng,i),event['ids'])
            w=second.adjust(w,second.perturb(rng),event['scores'],i)
        np.testing.assert_allclose(w,adapt['candidates'][-1]['w'],atol=1e-12,rtol=0)
        for v in checkpoints+adapt['candidates']:
            self.assertEqual(len(v['dev']),SIZES['dev'])
            self.assertEqual([sum(a[1] for a in v['dev']),np.mean([a[0] for a in v['dev']])],v['quality'])
        leader2=max(adapt['candidates'],key=lambda c:c['quality'])
        self.assertEqual(read('actor')['w'],leader['w']+leader2['w'])

    def check_run(self,scene,r):
        self.assertEqual(r['passed'],r['state']=='finish')
        self.assertEqual(bool(r['contacts']),r['state']=='collision')
        self.assertEqual(len(r['rails']),len(scene['sequence']))
        if r['passed']:
            margin=scene['motions'][-1][1] if scene.get('motions') else 0
            if 'motion' in scene:margin=scene['motion'][1]
            self.assertGreaterEqual(r['end']['x'],scene['sequence'][-1]['x']+margin+2.95)
            self.assertLess(abs(r['end']['y']),.29)
            self.assertLessEqual(r['end']['t'],24*len(r['rails'])+6)
        valid=all(z['speed'] is not None and z['speed']>=1.8 and z['gap']>0 and
                  z['over'] and z['airAtCentre'] and z['air']>100 for z in r['rails'])
        self.assertEqual(r['fast'],r['passed'] and valid)

    def test_results(self):
        rows=[]
        for stage in ('test','stress'):
            g=read(stage)
            self.assertEqual(g['stats'],describe(g['rows']))
            for x in g['rows']:
                self.assertEqual(set(ARMS),set(x['runs']))
                for k,r in x['runs'].items():
                    self.check_run(x['scene'],r)
                    for a in r['actions']:
                        if k=='fixed' and 'duration' in a:self.assertEqual(a['duration'],50)
                        if k=='no_update':self.assertEqual(a['updates'],0)
            rows.extend(g['rows'])
        self.assertEqual(read('summary')['total'],describe(rows))
        self.assertEqual(read('failures'),[dict(name=g['scene']['name'],mode=k,**r)
                         for g in rows for k,r in g['runs'].items() if not r['fast']])
        for g,a in zip(rows,read('audit')['rows'],strict=True):
            self.assertEqual(g['scene']['name'],a['name'])
            if g['runs']['flux']['fast']:
                self.assertEqual(len(a['events']),len(g['scene']['sequence']))
                for e in a['events']:
                    self.assertTrue(0<e['frontPush']<e['frontTuck']<e['frontExtend'])

    def test_fork(self):
        for row,spec in zip(read('fork')['rows'],fork.scenes(),strict=True):
            scene=row['scene']
            self.assertEqual(scene['sequence'],spec['sequence'])
            onset=scene['motions'][0][2]
            for k,c in row['runs'].items():
                for direction in ('toward','away'):
                    self.check_run(scene,c[direction])
                    self.assertLess(c[direction]['actions'][0]['t'],onset)
                if k!='flux':self.assertIsNone(c['first_command_delta_s'])
                else:self.assertGreater(c['first_command_delta_s'],0)

    def test_history(self):
        self.assertEqual(read('history'),prior('history'))
        self.assertEqual(len(read('history')),72)
        originals=[g for split in ('test','stress','moving') for g in prior(split)['rows']]
        for old,new in zip(originals,read('regression')['rows'],strict=True):
            self.assertEqual(old['scene'],new['scene'])
            for k,v in old['runs']['pulse'].items():self.assertEqual(v,new['runs']['pulse'][k])
            for r in new['runs'].values():self.check_run(new['scene'],r)

    def test_replay(self):
        index={g['scene']['name']:g for k in ('test','stress') for g in read(k)['rows']}
        for g in read('replay')['rows']:
            ref=index[g['scene']['name']]
            self.assertEqual(g['scene'],ref['scene'])
            self.assertEqual(len(g['tracks']),2)
            for t in g['tracks']:
                r=ref['runs'][t['policy']]
                self.assertEqual(t['state'],r['state'])
                self.assertEqual(t['rails'],r['rails'])
                self.assertAlmostEqual(t['seconds'],r['end']['t'])
                self.assertAlmostEqual(t['batteryJ'],r['end']['joules'])

    def test_recovery(self):
        from . import flux_recovery as recovery
        d=read('recovery')
        self.assertEqual(d['lock'],digest())
        self.assertEqual(d['protocol'],hashlib.sha256(Path(recovery.__file__).read_bytes()).hexdigest())
        for g,s in zip(d['rows'],recovery.samples(),strict=True):
            self.assertEqual(g['scene'],s)
            for k,h in g['runs'].items():
                for v in h.values():
                    self.check_run(s,v['result'])
                    self.assertGreater(v['forceTick'],v['impact'])
                self.assertEqual(h['clean']['impact'],h['push']['impact'])
                self.assertEqual(h['clean']['recoveryTicks']==h['push']['recoveryTicks'],k!='flux')

    def test_platform(self):
        self.assertEqual((ROOT/'regression-platform.json').read_bytes(),
                         (ROOT.parent/'pulse/regression.json').read_bytes())
