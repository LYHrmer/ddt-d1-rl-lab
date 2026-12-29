"""Contracts and reproduction tests. Held-out routes require a sealed run."""
from collections import Counter
from copy import deepcopy
from importlib import import_module
import json
import unittest
import numpy as np
from .cedar_course import SEEDS,COUNTS,courses
from .cedar_eval import ARMS,BRAKE,PRIMARY,SETS,actor,beat,check,describe,previous,read,evaluate
from .cedar_init import initial
from .cedar_train import GAMMA,key,schedule,start,scale,rollout
from .cedar_value import NY,NX,LIMIT,RANGE,project,targets,step,weights
from .span_stop import stopped


class Projection(unittest.TestCase):
    def test_independent_goals(self):
        from .vault_trial import World
        from .cedar_value import TORQUE,REST
        from .env import Q0
        plant=World(next(courses('inspect'))).p
        np.testing.assert_allclose(plant.scale,np.tile(LIMIT,4))
        np.testing.assert_allclose(plant.limits,np.tile(TORQUE,4))
        np.testing.assert_allclose(Q0,np.tile(REST,4))
        rng=np.random.default_rng(72115)
        for _ in range(420):
            c=(rng.uniform(-40,40,6),rng.uniform(-.6,.6,(4,3)),rng.uniform(-4,4))
            neutral=targets(c)+rng.uniform(-1.2,1.2,(4,4))*RANGE
            amp=np.array([.05,.05,.1,.1,10.,10.,1.5,.02])
            out,base,issued,_,_=project(c,neutral,rng.uniform(-1,1,8),amp)
            self.assertTrue(np.all(abs(issued)<=LIMIT))
            self.assertTrue(np.all((abs(issued-neutral)<=RANGE+1e-10)|(abs(issued-base)<1e-10)))
            np.testing.assert_equal(issued,targets(out))
            np.testing.assert_equal(project(c,neutral,np.zeros(8),amp)[2],base)
            np.testing.assert_equal(issued[:,0],base[:,0])
        c=(np.zeros(6),np.zeros((4,3)),0.)
        u=np.array([1.,-1.,1.,-1.,1.,-1.,0.,0.])
        r=project(c,targets(c),u,amp)[2]
        np.testing.assert_equal(r[:2,1:],-r[2:,1:])
        self.assertTrue((r[:2,1:]>0.).all())

    def test_prediction_fit(self):
        x=read('predict')
        self.assertEqual(read('init'),initial())
        np.testing.assert_allclose(np.linalg.solve(np.array(x['gram'])+.035*np.eye(16),x['rhs']).T,x['weights'])
        for split in ('identify','validate'):
            self.assertEqual([r[0] for r in x[split]['rows']],[s['name'] for s in courses(split)])
            self.assertEqual(sum((r[1]-1)*4 for r in x[split]['rows']),x[split]['n'])


class CedarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):check()

    def test_streams(self):
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        for name in ('axis','keel','vault','prism','span','lever','pivot'):
            old=import_module('.'+name+'_course',__package__)
            self.assertFalse(set(SEEDS.values())&set(old.SEEDS.values()))
        seen=set()
        signatures=set()
        for split,n in COUNTS.items():
            scenes=list(courses(split))
            self.assertEqual(len(scenes),n)
            for scene in scenes:
                self.assertNotIn(scene['noise'],seen)
                seen.add(scene['noise'])
                sig=json.dumps(scene['sequence'],sort_keys=True)
                self.assertNotIn(sig,signatures)
                signatures.add(sig)
            if split in SETS:self.assertEqual(scenes,[r['scene'] for r in read(split)['rows']])
            if split=='probe':self.assertEqual(scenes,[r['scene'] for r in read(split)])

    def test_return_learning(self):
        replay=read('update_check')
        self.assertTrue(replay['exactReproduction'])
        init=start('policy')[-1]()
        a,b,c=weights(init)
        self.assertEqual(a.size+b.size+c.size,2108)
        self.assertEqual(np.count_nonzero(c[:,1:])+NY,58)
        self.assertFalse(c[:,NX:].any())
        groups=list(schedule())
        self.assertEqual(len(groups),40)
        self.assertEqual(sum(map(len,groups)),736)
        for kind in GAMMA:
            prev=init
            logs=read('train_'+kind)
            self.assertEqual(replay['updates'][kind]['returns'],logs[0]['stats']['avgReturn'])
            for i,(g,o) in enumerate(zip(groups,logs,strict=True),1):
                tr=o['trials']
                self.assertEqual(o['epoch'],i)
                self.assertEqual(key(tr),o['key'])
                self.assertEqual([(r['name'],f,seed,p) for r,f,seed in g for p in (1,-1)],
                                 [(r['name'],r['stop'],r['seed'],r['sign']) for r in tr])
                self.assertEqual(o['stats']['ticks'],sum(v['ticks'] for v in tr))
                self.assertIn(len(o['stats']['updates']),range(1,5))
                self.assertTrue(all(v[2]<=.035 for v in o['stats']['updates']))
                self.assertNotEqual(prev,o['net'])
                prev=o['net']
                x,y,z=weights(prev)
                if kind=='rule':
                    np.testing.assert_equal(x,a)
                    np.testing.assert_equal(y,b)
                    self.assertFalse(z[:,1:][c[:,1:]==0].any())
                else:
                    self.assertTrue(z[:,NX:].any())
                    self.assertFalse(np.array_equal(x,a))
                    self.assertFalse(np.array_equal(y,b))
        scene,flag,seed=groups[0][0]
        info,x,y,cash=rollout((scene,init,seed,1,scale(1),flag))
        self.assertEqual(info,read('train_policy')[0]['trials'][0])
        self.assertTrue(np.isfinite(cash).all())
        h=np.zeros(len(b))
        rng=np.random.default_rng(seed)
        for packet,result in zip(x,y,strict=True):
            h,out=step((a,b,c),packet,h)
            np.testing.assert_allclose(out+rng.normal(size=NY)*scale(1),result,atol=1e-6,rtol=1e-6)

    def test_dev(self):
        names=[s['name'] for k in ('dev','stop_dev') for s in courses(k)]
        for k,v in read('selection').items():
            self.assertEqual([c['epoch'] for c in v['candidates']],[8,16,24,32,40])
            for c in v['candidates']:
                self.assertEqual([r['name'] for r in c['records']],names)
                self.assertEqual(c['key'],key(c['records']))
                self.assertEqual(c['cross'],key(c['records'][:64]))
                self.assertEqual(c['stop'],key(c['records'][64:]))
            self.assertEqual(v['best'],max(v['candidates'],key=lambda t:t['key'])['epoch'])
            self.assertEqual(actor('cedar' if k=='policy' else k),read('train_'+k)[v['best']-1]['net'])

    def test_gate_and_stop(self):
        failures=[]
        for split in SETS:
            study=read(split)
            self.assertEqual(study['lock'],read('lock'))
            for row in study['rows']:
                if split in ('test','stress'):self.assertEqual(tuple(row['runs']),ARMS)
                if split in ('brake','pair_stop'):self.assertEqual(tuple(row['runs']),BRAKE)
                for m,r in row['runs'].items():
                    ok=all(v['speed'] is not None and v['speed']>=1.8 and v['air']>100 and v['airAtCentre']
                           and v['over'] and v['gap']>0. for v in r['rails'])
                    self.assertEqual(r['fast'],r['state']=='finish' and ok)
                    if r['fast']:
                        self.assertFalse(r['contacts'] or r['brake'])
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertEqual(len(r['rails']),len(row['scene']['sequence']))
                    if m=='hold':
                        self.assertLessEqual(r['usage']['active'],r['usage']['slow'])
                        self.assertTrue(all(a[0]==a[1] for a in r['usage']['stages'].values()))
                    if m=='no_brake':
                        self.assertNotEqual(r['reason'],'forecast')
                        self.assertFalse(r['usage']['slow'])
                    if m=='cedar':
                        for e in r['effects']:
                            self.assertTrue(0<=e['gate']<=1)
                            self.assertEqual(len(e['u']),8)
                            if e['stage']=='brake':self.assertFalse(e['gate'] or any(e['u']))
                passed=stopped(row,'cedar',split.endswith('pair_stop')) if row['holds'] else row['runs']['cedar']['fast']
                if not passed:failures.append((split,row['scene']['name']))
            if study['rows'][0]['holds']:
                pair=split.endswith('pair_stop')
                for mode,v in study['stats'].items():
                    good=[r for r in study['rows'] if stopped(r,mode,pair)]
                    self.assertEqual(v['strictStop'],len(good))
                    for row in good:
                        b=row['runs'][mode]['brake']
                        self.assertGreaterEqual(b['rest'],.4)
                        self.assertEqual(b['duration'],2.)
                        self.assertGreater(row['holds'][mode]['minGap'],0.)
                        self.assertEqual(row['holds'][mode]['seconds'],6.)
                        failed=deepcopy(row)
                        failed['holds'][mode]['held']=False
                        self.assertFalse(stopped(failed,mode,pair))
        self.assertEqual(failures,[(r['dataset'],r['name']) for r in read('failures')])

    def test_pairs(self):
        rows=read('test')['rows']+read('stress')['rows']
        self.assertEqual(len(rows),224)
        self.assertEqual(sum(map(beat,rows)),64)
        self.assertEqual(Counter(r['scene']['group'] for r in rows),dict(single=56,triple=56,chain=56,rough=56))
        self.assertEqual(len(PRIMARY),21)
        s=read('summary')['all']
        self.assertEqual(set(s),set(ARMS))
        for mode,r in describe(rows).items():
            for k,v in r.items():self.assertEqual(s[mode][k],v)
        p=0.
        for j,m in enumerate(sorted(PRIMARY,key=lambda m:s[m]['p'])):
            p=max(p,min(1.,(len(PRIMARY)-j)*s[m]['p']))
            self.assertEqual(s[m]['holm'],p)
        for m,v in read('attribution').items():
            self.assertEqual(v['fast']['introduced'],s[m]['wins'])
            self.assertEqual(v['fast']['avoided'],s[m]['losses'])

    def test_archive(self):
        rows=read('archive')['rows']
        orig=previous.read('test')['rows']+previous.read('stress')['rows']
        self.assertEqual(len(rows),224)
        for a,b in zip(rows,orig,strict=True):
            self.assertEqual(a['scene'],b['scene'])
            self.assertEqual(a['runs']['pivot'],b['runs']['pivot'])
        self.assertEqual(len(read('regression')['rows']),1308)
        self.assertEqual(len(read('before')),45)
        self.assertEqual(read('review')['prior']['missed']['n'],5)
        self.assertEqual(read('review')['prior']['fall']['n'],14)

    def test_branch(self):
        from .cedar_probe import paired
        from .cedar_review import paired as describe_branch
        cases=read('probe')
        self.assertEqual(len(cases),96)
        self.assertEqual(describe_branch(cases),read('review')['probe'])
        for r in cases:
            if 'runs' not in r:continue
            self.assertEqual(len(r['runs']),3)
            self.assertEqual(len(r['x']),52)
            self.assertEqual(len(r['h']),16)
            for w in r['windows']:
                self.assertTrue(1<=len(w)<=16)
                self.assertEqual([z['tick'] for z in w],list(range(r['tick'],r['tick']+len(w))))
            self.assertTrue(all(z['gate']==0. for z in r['windows'][0]))
        scene=next(r for r in cases if 'runs' in r)
        self.assertEqual(json.loads(json.dumps(paired(scene['scene']))),scene)

    def test_execution(self):
        from .cedar_review import authority,timing
        rows=read('test')['rows']+read('stress')['rows']
        review=read('review')
        self.assertEqual(timing(rows),review['timing'])
        for m in ('cedar','additive'):
            d=authority(rows,m)
            self.assertEqual(d,review['authority'][m])
            for r in rows:
                z=r['audit'][m]
                self.assertEqual(z['n'],r['runs'][m]['usage']['n'])
                self.assertTrue(z['sameVisible']<=z['sameStage']<=z['flips'])
                req,lost,tgt,out,_,executed,first,any_,sat,one,five=map(np.array,z['stats'])
                self.assertTrue(np.all(lost<=req))
                self.assertTrue(np.all(tgt>=executed))
                self.assertTrue(np.all((executed>=any_)&(any_>=first)&(any_>=one)&(one>=five)))
                self.assertTrue(np.all(sat<=5*z['n']))
                if m=='cedar':self.assertFalse(out.any())
            result,_,audit=evaluate((rows[0]['scene'],m,'test'))
            self.assertEqual(json.loads(json.dumps(result)),rows[0]['runs'][m])
            self.assertEqual(audit,rows[0]['audit'][m])
