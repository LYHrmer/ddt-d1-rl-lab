"""Invariants checked on all sealed scenes, including failed runs."""
from collections import Counter
import unittest
import numpy as np
from .vista_course import courses,COUNTS,SEEDS
from .vista_eval import check,actor,read,ARMS,BRAKE,SETS,describe,previous
from .span_stop import stopped
from .span_review import missed
from .vista_policy import predict


class Vista(unittest.TestCase):
    def test_lock(self):
        check()
        self.assertEqual(read('lock')['arms'],list(ARMS))

    def test_split(self):
        self.assertEqual(len(set(SEEDS.values())),len(SEEDS))
        seen=set()
        for split in ('train','stop_train','route','dev','stop_dev','test','stress','brake','pair_stop'):
            rows=list(courses(split))
            self.assertEqual(len(rows),COUNTS[split])
            if split in ('test','stress','brake','pair_stop'):
                self.assertEqual(rows,[r['scene'] for r in read(split)['rows']])
            for s in rows:
                key=tuple((u['x'],u['h'],u['d']) for u in s['sequence'])
                self.assertNotIn(key,seen)
                seen.add(key)
        records=read('pairs')
        self.assertEqual([r['name'] for r in records],[s['name'] for k in ('train','stop_train') for s in courses(k)])
        self.assertEqual(Counter(t['action'] for r in records for t in r['trials']),dict(jump=693,stop=544))

    def test_actuation(self):
        for split in ('test','stress'):
            for row in read(split)['rows']:
                r=row['runs']['vista']
                self.assertTrue(all(z[1] in ('stop','jump') for z in r['choices']))
                for t,name,q,*rest in r['choices']:
                    if q>0 and name=='jump':
                        self.assertIn(round((t-1)*.02,4),[round(e['t'],4) for e in r['actions']])
                    if q>0 and name=='stop':
                        self.assertEqual(r['reason'],'forecast')
                        self.assertAlmostEqual(r['brake']['t'],t*.02)
                self.assertEqual(row['audit']['vista']['flips'],r['usage']['flips'])

    def test_ablation(self):
        for mode,indices in [('no_reach',[18,19]),('no_space',[12,13,14,15,16,17])]:
            for task in ('stop','jump'):
                w=[np.asarray(t) for t in actor('vista')['heads'][task+'_'+mode]]
                a=np.ones(28);b=a.copy();b[indices]=-1.
                self.assertEqual(predict(w,a),predict(w,b))

    def test_scores(self):
        failures=set()
        for split in SETS:
            o=read(split)
            self.assertEqual(o['lock'],read('lock'))
            if split in ('test','stress','brake','pair_stop'):
                arms=ARMS if split in ('test','stress') else BRAKE
                self.assertTrue(all(tuple(row['runs'])==arms for row in o['rows']))
            for m,g in o['stats'].items():
                n=0
                for row in o['rows']:
                    r=row['runs'][m]
                    if row['holds']:ok=stopped(row,m,split.endswith('pair_stop'))
                    else:
                        ok=r['state']=='finish' and all(l['speed']>=1.8 and l['air']>100 and l['gap']>0
                            and l['over'] and l['airAtCentre'] for l in r['rails'])
                        self.assertEqual(ok,r['fast'])
                        if ok:
                            self.assertLess(abs(r['end']['y']),.29)
                            self.assertFalse(r['contacts'])
                    n+=ok
                    if not ok and m=='vista':failures.add((split,row['scene']['name']))
                self.assertEqual(g.get('strictStop',g['success']),n)
        self.assertEqual(failures,{(f['dataset'],f['name']) for f in read('failures')})

    def test_archive(self):
        past=[row for s in ('test','stress') for row in previous.read(s)['rows']]
        new=read('archive')['rows']
        for a,b in zip(past,new,strict=True):
            self.assertEqual(a['scene'],b['scene'])
            self.assertEqual(a['runs']['cedar'],b['runs']['cedar'])
        self.assertEqual(sum(missed(r['runs']['cedar']) for r in new),16)
        self.assertEqual(sum(r['runs']['cedar']['reason']=='forecast' for r in new),13)

    def test_summary(self):
        data=describe(read('test')['rows']+read('stress')['rows'])
        all_stats=read('summary')['all']
        for k,stats in data.items():
            self.assertEqual(stats['success'],all_stats[k]['success'])
            self.assertEqual(stats['wins']-stats['losses'],data['vista']['success']-stats['success'])
            self.assertEqual(stats['n'],224)
            if k!='vista':self.assertLessEqual(stats['p'],all_stats[k]['holm'])
