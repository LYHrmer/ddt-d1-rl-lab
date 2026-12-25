"""Compare steady policies on archival and new random cases in native MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest
import numpy as np

from .grip_coord import Coordinated
from .grip_reserve_steady import ROOT,Steady,load_steady,choose
from .grip_reserve_steady_train import archive
from .grip_reserve_steady_fit import fit
from .grip_train import samples
from .test_grip_joint import trial,record,summary

SEED=748204


def fresh():
    rng=np.random.default_rng(SEED)
    for group,n,width in [('low',128,.35),('mixed',48,.15)]:
        for i,d in enumerate(samples(rng,n)):
            if group=='mixed':
                d.update(mu=rng.uniform(.70,.92),low=rng.uniform(.35,.45),offset=rng.uniform(-.15,.15),
                         mode='smooth' if i%2==0 else 'patch')
            yield dict(group=group,index=group+str(i),domain=d,command=.45+width*(i+rng.random())/n)


def observe(c,controller):
    speed_log=[]
    stream=[]
    acted=False
    class Probe(controller):
        def step(self,body,speed,edges,delta,axle,force):
            nonlocal acted
            tall=any(-.42<x<.48 and .073<h<.125 for x,h in edges)
            speed_log.append([float(speed),int(tall)])
            out=super().step(body,speed,edges,delta,axle,force)
            acted=acted or getattr(self,'steady_count',0)>0
            f,r=sum(force[:2]),sum(force[2:])
            stream.append((f/(f+r) if tall and f+r>=50. else None,
                           max(out[2],out[5]) if tall else None))
            return out
    result=trial(c,Probe)
    samples=np.array(speed_log)
    ids=np.flatnonzero(samples[:,1])
    result['min_300ms_mps']=None
    if len(ids) and ids[-1]-ids[0]>=14:
        means=np.convolve(samples[ids[0]:ids[-1]+1,0],np.full(15,1/15),'valid')
        result['min_300ms_mps']=float(means.min())
    diff=[abs(m[0]-n[0]) for m,n in zip(stream,stream[1:]) if m[0] is not None and n[0] is not None]
    command=[u for _,u in stream if u is not None]
    result.update(load_jump=float(np.mean(diff)) if diff else 0.,load_tv=float(sum(diff)),
                  wheel_cap_ms=20*sum(int(v>=4.99) for v in command))
    return result,acted


def pair(job):
    case,check=job
    right,acted=observe(case,Steady)
    if case['command']>=.60 and acted:
        raise ValueError('Unexpected upper-speed change')
    if acted or check:
        left,_=observe(case,Coordinated)
        if not acted and left!=right:
            raise ValueError('Identity replay changed')
    else:
        left=right
    return dict(record(case,left,right),acted=acted,identical_reuse=not(acted or check))


def release_cases():
    data=json.loads((ROOT/'training.json').read_text())
    proposals={v['row']:v for v in data['rows']}
    _,rules=load_steady()
    original=archive()
    assert sorted(proposals)==[i for i,c in enumerate(original) if c['command']<.60]
    for i,c in enumerate(original):
        old=c['current']
        cached=proposals.get(i)
        enabled=cached and choose(rules,cached['features'])
        new=cached['candidate'] if enabled else old
        yield dict(record(c,old,new),source_row=i)


def aggregate(rows):
    result=summary(rows)
    if 'acted' in rows[0]:
        result['acted']=sum(r['acted'] for r in rows)
        result['identical_reuse']=sum(r['identical_reuse'] for r in rows)
    matched=[r for r in rows if r['previous']['passed'] and r['current']['passed']]
    for name in ('previous','current'):
        g=result[name]
        for status in ('fallen','stall'):
            g[status]=sum(r[name]['state']==status for r in rows)
        if matched and 'min_300ms_mps' in matched[0][name]:
            for key in ('min_300ms_mps','load_jump','load_tv','wheel_cap_ms'):
                g[key]=float(np.mean([r[name][key] for r in matched]))
    return result


def verify(case):
    result=trial(case,Steady)
    if result!=case['current']:
        raise RuntimeError('Archive playback disagreement',case['index'])
    return case['index']


class TestReserveSteady(unittest.TestCase):
    def test_selection(self):
        rows=json.loads((ROOT/'training.json').read_text())['rows']
        self.assertEqual(fit(rows,archive())['rules'],load_steady()[1])
        self.assertTrue(all(r['current']['passed'] for r in release_cases()))

    def test_reset_and_ramp(self):
        actor=Steady()
        prior=Coordinated()
        for cmd in [.65,.62,.58,.51,.51,.51]:
            args=(np.array([cmd,.45,cmd-.45,.05,.03]),.45,[(.08,.08)],np.zeros(6),(.47,.46),[120,125,60,61])
            np.testing.assert_array_equal(actor.step(*args),prior.step(*args))
            self.assertFalse(actor.steady_enabled)
            self.assertEqual(actor.steady_count,0)
        actor.reset()
        self.assertIsNone(actor.steady_enabled)
        self.assertIsNone(actor.steady_context)

    def test_low_ramp(self):
        actor=Steady()
        for cmd in [.53,.51]:
            actor.step(np.array([cmd,.45,cmd-.45,.05,.03]),.45,[(.08,.08)],np.zeros(6),(.47,.46),[120,125,60,61])
        self.assertFalse(actor.steady_enabled)

    def test_recovered(self):
        for r in release_cases():
            if not r['previous']['passed']:
                with self.subTest(case=r['index']):
                    self.assertEqual(verify(r),r['index'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--resume-upper',type=Path,
                        help='Reuse identity records for commands at or above 0.60 m/s')
    a=parser.parse_args()
    if a.full and a.resume_upper:
        parser.error('Full replay always starts from rest')
    cases=list(fresh())
    upper={}
    if a.resume_upper:
        snapshot=json.loads(a.resume_upper.read_text())
        if snapshot['seed']!=SEED or snapshot['baseline']!='4d2b129':
            raise ValueError('Unrelated baseline')
        for i,(c,r) in enumerate(zip(cases,snapshot['held'],strict=True)):
            if c['command']<.60:continue
            if any(c[k]!=r[k] for k in c) or r['acted'] or r['current']!=r['previous']:
                raise ValueError('Mismatched high-speed identity trial')
            upper[i]=r
    history=list(release_cases())
    hard=[c for c in history if not c['previous']['passed']]
    assert len(hard)==8 and len(history)==997
    audit=history if a.full else hard+[c for i,c in enumerate(history) if i%41==0]
    held=[]
    with ProcessPoolExecutor(a.workers) as pool:
        ids=list(pool.map(verify,audit))
        checked=[dict(row=c['source_row'],index=i) for c,i in zip(audit,ids,strict=True)]
        print('From-rest checks',len(checked),flush=True)
        jobs=((c,a.full or i%10==0) for i,c in enumerate(cases) if i not in upper)
        new=iter(pool.map(pair,jobs))
        for i in range(len(cases)):
            held.append(upper[i] if i in upper else next(new))
            if not (i+1)%16:print('Paired',i+1,flush=True)
    groups=dict(history=history,hard=hard,low=held[:128],mixed=held[128:],held=held,
                slow=[r for r in held if r['command']<.60])
    stats={k:aggregate(v) for k,v in groups.items()}
    for k,v in stats.items():print(k,v,flush=True)
    result=dict(baseline='4d2b129',seed=SEED,checked=checked,summary=stats,held=held)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'evaluation.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
