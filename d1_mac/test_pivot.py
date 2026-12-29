"""Contracts for the preregistered Pivot study. Never invoked to tune a policy."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np

from .pivot_course import SEEDS,COUNTS,courses
from .pivot_eval import ARMS,PRIMARY,BRAKE,SETS,actor,beat,check,describe,previous,read
from .pivot_gate import key,paired,advantage
from .pivot_train import SEED,BATCH,SIZE,make,initial,spread
from .pivot_value import unpack,critic
from .span_stop import stopped


class PivotTest(unittest.TestCase):
    def test_streams(self):
        from .lever_course import SEEDS as old
        check()
        self.assertFalse(set(SEEDS.values())&set(old.values()))
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        seen=set()
        for split,n in COUNTS.items():
            rows=list(courses(split))
            self.assertEqual(len(rows),n)
            for r in rows:
                self.assertNotIn(r['noise'],seen)
                seen.add(r['noise'])
            if split in SETS:
                self.assertEqual(rows,[r['scene'] for r in read(split)['rows']])
            if split in ('match','probe','halt'):
                self.assertEqual([r['name'] for r in rows],[r['name'] for r in read(split)])

    def test_policy_updates_from_returns(self):
        self.assertEqual(make(initial()),read('init'))
        self.assertEqual((np.count_nonzero(spread(False)),np.count_nonzero(spread(True))),(1104,12))
        for kind in ('train','route'):
            data=read(kind)
            first=kind=='train'
            rng=np.random.default_rng(SEED+(not first))
            names=[r['name'] for r in courses(kind)]
            order=rng.permutation(len(names)).reshape(-1,BATCH)
            w={k:initial(k=='rule') if first else np.array(read('intermediate')[k]['w']) for k in ('policy','rule')}
            velocity={k:np.zeros(SIZE) for k in w}
            stride=5 if first else 4
            for j,(record,ids) in enumerate(zip(data,order,strict=True),1):
                trials=record['trials']
                self.assertEqual([r['name'] for r in trials],[names[i] for i in ids for _ in range(stride)])
                if first:
                    for i in range(0,len(trials),5):
                        self.assertEqual(trials[i].get('prefix'),trials[i+1].get('prefix'))
                        self.assertEqual(trials[i].get('prefix'),trials[i+4].get('prefix'))
                scale=(1. if j<=len(order)*.6 else .67)*(1. if first else .55)
                for ix,k in enumerate(w):
                    eps=rng.normal(size=(BATCH,SIZE))
                    d=[a['reward']-b['reward'] for a,b in zip(trials[2*ix::stride],trials[2*ix+1::stride],strict=True)]
                    gradient=np.einsum('i,ij->j',np.tanh([.9*x for x in d]),eps)/BATCH
                    velocity[k]=.32*velocity[k]+gradient
                    w[k]+=.47*scale*spread(k=='rule')*velocity[k]
                    np.testing.assert_allclose(w[k],record['params'][k],atol=1e-14,rtol=0)

    def test_selection(self):
        for mode,selected in read('selection').items():
            c=selected['candidates']
            for v in c:
                self.assertEqual(v['key'],key(v['trials']))
                self.assertEqual([s['name'] for s in courses('dev')],[r['name'] for r in v['trials']])
            best=max(range(len(c)),key=lambda i:c[i]['key'])
            self.assertEqual(best,selected['best'])
            if mode=='rule':self.assertEqual(c[best]['net'],actor('rule'))
            else:shared=c[best]['net']
        confirm=read('confirmation')
        self.assertEqual(confirm['best'],max(range(2),key=lambda j:key(confirm['candidates'][j]['trials'])))
        for v in confirm['candidates']:
            self.assertEqual([r['name'] for r in v['trials']],[s['name'] for s in courses('confirm')])
        choices=[shared,dict(shared,cut=0.,critic=read('specialist')['critic'])]
        self.assertEqual(actor('pivot'),choices[confirm['best']])
        self.assertEqual(actor('other_critic'),choices[1-confirm['best']])
        cal=read('calibration')
        self.assertEqual(cal['candidates'][cal['best']],max(cal['candidates'],key=lambda v:key(v['trials'])))
        self.assertEqual(shared['cut'],cal['candidates'][cal['best']]['cut'])
        b=read('stop_training')
        self.assertEqual(max(b['dev'][1:],key=lambda v:v['key'])['w'],actor('pivot')['stopping'])
        self.assertEqual(len(actor('pivot')['critic']),5)

    def test_motor_ablations(self):
        w=actor('pivot')
        c=unpack(w['w'])[2]
        init=unpack(actor('initial')['w'])[2]
        for mode in ('prior_motor','offset_motor'):
            net=actor(mode)
            self.assertEqual(dict(net,w=None),dict(w,w=None))
            a,b,d=unpack(net['w'])
            a0,b0,_=unpack(w['w'])
            for x,y in ((a,a0),(b,b0),(d[0],c[0]),(d[1:,1:],init[1:,1:])):
                np.testing.assert_equal(x,y)
            np.testing.assert_equal(d[1:,0],(c if mode=='offset_motor' else init)[1:,0])
            self.assertFalse(np.array_equal(d[1:,1:],c[1:,1:]))

    def test_one_interval_only(self):
        folds={r['name']:r for r in read('crossfit')}
        self.assertEqual(set(v['fold'] for v in folds.values()),{0,1,2,3})
        for split in ('match','probe'):
            rows=read(split)
            for i,r in enumerate(rows):
                self.assertEqual(r['anchor'],('first','next')[i//4%2])
                if 'runs' not in r:continue
                self.assertEqual(len(r['x']),48)
                self.assertEqual(r['runs'][0]['active'],0)
                if split=='match':
                    self.assertEqual(folds[r['name']]['observed'],advantage(r))
                else:
                    self.assertEqual(len(r['runs']),3)
                    self.assertAlmostEqual(r['adv'],critic(actor('pivot')['critic'],r['x']))
                    if r['adv']<=actor('pivot')['cut']:
                        self.assertEqual(r['runs'][0],r['runs'][2])
            i=next(i for i,r in enumerate(rows) if 'runs' in r and r['anchor']=='next')
            scene=list(courses(split))[i]
            net=actor('pivot') if split=='probe' else read('base')
            self.assertEqual(paired((scene,net,'next',split=='probe')),rows[i])

    def test_gates(self):
        check()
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
                    if m=='hold':self.assertFalse(any(v[2] for k,v in r['usage'].items() if k!='brake'))
                    if m=='no_brake':self.assertNotEqual(r['reason'],'forecast')
                    if m=='pivot':
                        for e in r['effects']:
                            self.assertTrue(0<=e['gate']<=1)
                            self.assertEqual(len(e['u']),8)
                            if e['stage']=='brake':self.assertEqual(e['option']==6,e['index']==2)
                            if not e['gate']:self.assertLess(max(map(abs,e['u'])),.00012)  # rounded to 1e-5
                ok=stopped(row,'pivot',split.endswith('pair_stop')) if row['holds'] else row['runs']['pivot']['fast']
                if not ok:failures.append((split,row['scene']['name']))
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
        self.assertEqual(set(Counter(r['scene']['group'] for r in rows).values()),{56})
        self.assertEqual(len(PRIMARY),19)
        s=read('summary')['all']
        self.assertEqual(set(s),set(ARMS))
        for mode,r in describe(rows).items():
            for k,v in r.items():self.assertEqual(s[mode][k],v)
        p=0.
        for j,m in enumerate(sorted(PRIMARY,key=lambda m:s[m]['p'])):
            p=max(p,min(1.,(len(PRIMARY)-j)*s[m]['p']))
            self.assertEqual(s[m]['holm'],p)

    def test_archive(self):
        rows=read('archive')['rows']
        orig=previous.read('test')['rows']+previous.read('stress')['rows']
        self.assertEqual(len(rows),224)
        for a,b in zip(rows,orig,strict=True):
            self.assertEqual(a['scene'],b['scene'])
            self.assertEqual(a['runs']['lever'],b['runs']['lever'])
        self.assertEqual(len(read('regression')['rows']),1084)
        self.assertEqual(len(read('before')),53)
        self.assertEqual(read('review')['prior']['missed']['n'],7)
        self.assertEqual(read('review')['prior']['fall']['n'],12)

    def test_independent_action_audit(self):
        from .pivot_authority import verify
        from .pivot_decisions import audit
        verify()
        rows=read('test')['rows']+read('stress')['rows']
        decisions=read('decisions')['all']
        original=audit(rows)
        for k in ('intervals','choices','n','distinct','minMargin','nonpositive','causes','misses'):
            self.assertEqual(decisions[k],original[k])
        self.assertEqual(decisions['requests'],read('review')['gates']['all']['n'])
        self.assertEqual(sum(decisions['choices']),read('review')['groups']['all']['pivot']['usage']['brake'][0])
        for m,v in read('attribution').items():
            s=read('summary')['all'][m]
            self.assertEqual(v['fast']['introduced'],s['wins'])
            self.assertEqual(v['fast']['avoided'],s['losses'])
