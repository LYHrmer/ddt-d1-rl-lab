"""From-rest trials. All contact and propulsion diagnostics are read-only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
import argparse
import json
import unittest
import numpy as np
from .grip_coord import Coordinated
from .grip_reserve import Reserve, CAP, policy
from .reserve_cases import ROOT, SEED, archive, fresh, evaluate
from .test_grip_wide import summary


def measure(case,version,action=None):
    controller=Coordinated if version=='previous' else Reserve
    class Meter(controller):
        def step(self,body,speed,edges,delta,axle,force):
            out=super().step(body,speed,edges,delta,axle,force)
            if self.braking>=.01 and self.coord_gain>0:
                f,r=sum(force[:2]),sum(force[2:])
                frac=f/(f+r) if f+r>=50. else None
                stream.append((frac,f,r,max(out[2],out[5]),out[2],out[5],body[0]-speed))
            return out
    stream=[]
    omit={} if version in ('previous','current') else dict(omit=version)
    if action is not None:
        omit['action']=action
    r=evaluate(case,partial(Meter,**omit))
    # Consecutive loaded frames only. Ignore flight and do not smooth the measured forces.
    diff=[abs(a[0]-b[0]) for a,b in zip(stream,stream[1:]) if a[0] is not None and b[0] is not None]
    r.update(load_tv=float(sum(diff)),load_transitions=len(diff),
             load_jump=float(np.mean(diff)) if diff else 0.,frames=len(stream),
             wheel_cap_ms=20*sum(int(d[3]>=4.99) for d in stream),
             drive_gap=float(np.mean([5.-d[3] for d in stream])) if stream else 0.,
             rear_cap_ms=20*sum(int(d[5]>=4.99) for d in stream))
    return r

def with_previous(c):
    old=measure(c,'previous')
    if 'previous' in c and any(c['previous'][k]!=old[k] for k in c['previous']):
        raise ValueError('Changed release',c['batch'],c['group'],c['index'])
    return dict(c,previous=old)

def report(rows):
    data=summary(rows)
    common=[r for r in rows if r['previous']['passed'] and r['current']['passed']]
    for k in ('previous','current'):
        data[k]['fallen']=sum(r[k]['state']=='fallen' for r in rows)
        data[k]['stalled']=sum(r[k]['state']=='stall' for r in rows)
        if common:
            for field in ['load_tv','load_jump','drive_gap','wheel_cap_ms','rear_cap_ms']:
                data[k][field]=float(np.mean([r[k][field] for r in common]))
    return data

def store(rows,path):
    groups={}
    for c in rows:
        g=c['batch']+'-'+c['group']
        groups.setdefault(g,[]).append(c)
    groups['all']=[dict(c,index=f"{c['batch']}-{c['group']}-{c['index']}") for c in rows]
    result={g:report(rr) for g,rr in groups.items()}
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(dict(reference='4d2b129',seed=SEED,groups=result,rows=rows),
                               separators=(',',':'),allow_nan=False)+'\n')
    for g,s in result.items():
        print(g,s['previous']['passed'],s['current']['passed'],s['n'],len(s['fixed']),len(s['lost']),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--phase',choices=['previous','current','collect','merge','ablation','both','screen'],default='both')
    args=p.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    cache=args.work/'previous.json'
    cases=list(archive())+list(fresh())
    with ProcessPoolExecutor(args.workers) as pool:
        if args.phase in ('previous','both'):
            rows=[]
            for c in pool.map(with_previous,cases):
                rows.append(c)
                if len(rows)%32==0:print('previous',len(rows),flush=True)
            cache.write_text(json.dumps(rows,allow_nan=False))
            if args.phase=='previous':return
        if args.phase=='collect':
            for name,part in [('archive',cases[:304]),('blind',cases[304:])]:
                pending=[]
                for i,(c,tr) in enumerate(zip(part,pool.map(partial(measure,version='current'),part),strict=True)):
                    pending.append(dict(c,current=tr))
                    if i%32==31:print(name,i+1,flush=True)
                (args.work/(name+'-current.json')).write_text(json.dumps(pending,allow_nan=False))
            return
        rows=json.loads(cache.read_text())
        for r,c in zip(rows,cases,strict=True):
            if any(c[k]!=r[k] for k in c if k!='previous'):raise ValueError('Changed trial')
        if args.phase=='screen':
            # Only historical rows enter the second policy search.
            output=args.work/'first'
            action=np.asarray(json.loads((output/'policy.json').read_text())['action'])
            experiment=partial(measure,version='current',action=action)
            for r,tr in zip(rows[:304],pool.map(experiment,rows[:304]),strict=True):
                r['current']=tr
            store(rows[:304],output/'archive.json')
            return
        if args.phase=='ablation':
            data=json.loads((args.out/'blind.json').read_text())['rows']
            base=data[::3]
            result={}
            for mode in ('drive','transfer'):
                for b,tr in zip(base,pool.map(partial(measure,version=mode),base),strict=True):
                    b[mode]=tr
                result[mode]=report([dict(b,current=b[mode]) for b in base])
            result['full']=report(base)
            (args.out/'ablation.json').write_text(json.dumps(dict(groups=result,rows=base),separators=(',',':'),allow_nan=False)+'\n')
            return
        for name,part in [('archive',rows[:304]),('blind',rows[304:])]:
            if args.phase=='merge':
                calculated=json.loads((args.work/(name+'-current.json')).read_text())
                for r,tr in zip(part,calculated,strict=True):
                    if any(v!=tr[k] for k,v in r.items() if k!='previous'):
                        raise ValueError('Different commands or physics')
                    r['current']=tr['current']
                store(part,args.out/(name+'.json'))
                continue
            for i,(r,tr) in enumerate(zip(part,pool.map(partial(measure,version='current'),part),strict=True)):
                r['current']=tr
                if i%32==31:print(name,i+1,flush=True)
            store(part,args.out/(name+'.json'))

class TestReserve(unittest.TestCase):
    def test_selector(self):
        from .select_reserve import rank
        data=json.loads((ROOT/'training.json').read_text())
        finalists=[r for r in data['shortlist'] if 'challenge' in r]
        self.assertEqual(len(finalists),4)
        for row in finalists:
            self.assertEqual(row['screen'][0][:2],[1,4])
            self.assertAlmostEqual(row['total'],rank(row['challenge'])+rank(row['screen']))
        self.assertEqual(max(finalists,key=lambda r:r['total'])['action'],
                         json.loads((ROOT/'policy.json').read_text())['action'])

    def test_zero_braking_and_reset(self):
        a,b=Reserve(),Coordinated()
        for cmd in (.62,.70,.75,.75):
            args=(np.array([cmd,.48,cmd-.48,-.42,-.07]),.48,[(.085,.08)],
                  np.zeros(6),(.53,.52),[4.,4.,152.,152.])
            np.testing.assert_array_equal(a.step(*args),b.step(*args))
        self.assertEqual(a.reserve_steps,0)
        a.reset()
        self.assertIsNone(a.prev_output)
        self.assertEqual((a.error,a.intensity,a.share,a.reserve_steps),(0.,0.,0.,0))

    def test_saturation(self):
        # Exercise the actuator limits even on inputs rejected by the selector.
        a=Reserve(action=policy()[0])
        for speed in np.linspace(.78,.45,40):
            u=a.step(np.array([speed,.02,speed-.02,-2.,-.04]),.03,
                     [(.12,.08),(-.18,.08)],np.zeros(6),(.2,.1),[100.,100.,240.,240.])
            self.assertTrue((np.abs(u)<=CAP+1e-12).all())
        self.assertGreater(a.reserve_steps,0)

    def test_admission(self):
        from .reserve_context import enabled
        data=json.loads((ROOT/'guard.json').read_text())
        tree=policy()[1]
        self.assertEqual(tree,max((r for r in data['candidates'] if r['keep46']),
                                  key=lambda r:r['score'])['tree'])
        self.assertTrue(enabled(tree,data['trials'][46]['x']))
        a=Reserve()
        self.assertIsNone(a.recovery_enabled)
        a.recovery_enabled=False
        a.reset()
        self.assertIsNone(a.recovery_enabled)
        for r,trial in zip(json.loads((ROOT/'archive.json').read_text())['rows'],data['trials'],strict=True):
            if trial['x'] is None or not enabled(tree,trial['x']):
                self.assertEqual(r['current'],r['previous'])
            else:
                self.assertEqual((r['current']['passed'],r['current']['active_steps']),
                                 (trial['passed'],trial['active']))

    def test_frozen_trials(self):
        runs=json.loads((ROOT/'archive.json').read_text())['rows']
        self.assertEqual(len(runs),304)
        self.assertEqual(sum(not r['previous']['passed'] for r in runs),38)
        a=runs[46]
        self.assertEqual((a['group'],a['index'],a['previous']['state']),('brake',46,'stall'))
        self.assertEqual(measure(a,'current'),a['current'])
        self.assertEqual((a['current']['passed'],a['current']['active_steps']),(True,4))
        for row in runs:
            self.assertGreaterEqual(row['current']['drive_gap'],-1e-9)
        blind=json.loads((ROOT/'blind.json').read_text())['rows']
        self.assertEqual(len(blind),192)
        self.assertTrue(set(c['start'] for c in runs).isdisjoint(c['start'] for c in blind))
        for trial,expected in zip(blind,fresh(),strict=True):
            self.assertTrue(all(trial[k]==v for k,v in expected.items()))


if __name__=='__main__':main()
