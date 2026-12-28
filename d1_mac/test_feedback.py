"""Evaluate the locked online recovery policy on new from-rest deceleration commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_phase import Phase
from .margin_cases import measure
from .phase_cases import ROOT as PHASE
from .phase_diagnostics import compare
from .reserve_cases import fresh
from .select_phase import save
from .test_axle import name
from .test_margin import report
from .test_phase import comparison

ROOT=PHASE.parent/'stair_feedback'
SEED=9204511
REFERENCE='b0ebefa'
ABLATIONS=('hold','once','capacity')


def independent():
    rows=[dict(c,batch='feedback') for c in fresh(SEED,n=96)]
    def keys(items):
        domains={json.dumps(r['domain'],sort_keys=True) for r in items}
        ramps={tuple(r[k] for k in ('start','end','onset_s','duration_s')) for r in items}
        return domains,ramps
    new=keys(rows)
    if any(len(k)!=192 for k in new):
        raise ValueError('Duplicate feedback domains or commands')
    for split in ('archive','blind'):
        old=json.loads((PHASE/(split+'.json')).read_text())['rows']
        if any(a.intersection(b) for a,b in zip(new,keys(old))):
            raise ValueError('New domains or commands overlap Phase '+split)
    return rows


def signatures(include_candidate):
    files=[PHASE/'policy.json',PHASE/'risk.json']
    if include_candidate:files.append(ROOT/'policy.json')
    return {str(p.relative_to(ROOT.parent)):sha256(p.read_bytes()).hexdigest() for p in files}


def reference(c):
    data,actor=measure(c,Phase)
    return dict(c,previous=data,previous_mode=actor.selected_mode,previous_ticks=actor.phase_steps)


def evaluate(c,ablate=None):
    # Keep the new policy out of the reference worker, including at import time.
    from .grip_feedback import Feedback
    transitions=[]
    class Audit(Feedback):
        def step(self,*args):
            before=self.in_recovery
            action=super().step(*args)
            diff=np.abs(action-self.applied_margin)
            if not self.in_recovery and np.any(diff>1.e-9):
                raise ValueError('Stale correction after exit '+name(c))
            if self.checked:
                for j,load in enumerate(self.contact_phase):
                    if not load and np.any(diff[3*j:3*j+3]>1.e-9):
                        raise ValueError('Additional command on unloaded axle '+name(c))
            if before!=self.in_recovery:
                event='enter' if self.in_recovery else ('exit' if self.checked else 'forced')
                transitions.append([self.checks,event,float(self.capacity) if self.checked else None])
            return action
    data,actor=measure(c,Audit,ablate=ablate)
    fields=('checks','entries','exits','forced_exits','reentries','active_ticks','changes')
    counts={k:int(getattr(actor,k)) for k in fields}
    if not (0<=actor.capacity_min<=1 and 0<=actor.changes<=actor.active_ticks<=actor.checks
            and actor.entries==actor.exits+actor.forced_exits+int(actor.in_recovery)
            and actor.checks==data['frames']):
        raise ValueError('Invalid intervention counters '+name(c))
    return dict(c,current=data,capacity_min=float(actor.capacity_min),transitions=transitions,
                ended_active=bool(actor.in_recovery),**counts)


def durations(r):
    # Entering includes the present tick. A policy exit is already off on
    # its tick. Crossing the window boundary does not advance the counter.
    start=None
    lengths=[]
    for tick,event,_ in r['transitions']:
        if event=='enter':
            if start is not None:raise ValueError('Double entry '+name(r))
            start=tick
        else:
            if start is None:raise ValueError('Unmatched exit '+name(r))
            lengths.append(tick-start+int(event=='forced'))
            start=None
    if start is not None:lengths.append(r['checks']-start+1)
    if sum(lengths)!=r['active_ticks'] or any(n<1 for n in lengths):
        raise ValueError('Incorrect activation duration '+name(r))
    return lengths


def summary(rows):
    data=report(rows)
    if data['matched']:
        data['paired_bootstrap']=compare(rows,'previous')
    def full(r):
        return r['passed'] and r['active_steps']==4
    data['gained_active4']=[name(r) for r in rows if full(r['current']) and not full(r['previous'])]
    data['lost_active4']=[name(r) for r in rows if full(r['previous']) and not full(r['current'])]
    counts=('checks','entries','exits','forced_exits','reentries','active_ticks','changes','previous_ticks')
    lengths=[n for r in rows for n in durations(r)]
    data['interventions']=dict(
        one_tick_bursts=lengths.count(1),
        median_active_ms=float(np.median(lengths)*20.) if lengths else None,
        totals={k:sum(r[k] for r in rows) for k in counts},
        previous=sum(r['previous_ticks']>0 for r in rows),
        entered=sum(r['entries']>0 for r in rows),
        exited=sum(r['exits']>0 for r in rows),
        reentered=sum(r['reentries']>0 for r in rows),
        ended_active=sum(r['ended_active'] for r in rows),
        changed=sum(r['changes']>0 for r in rows),
        min_capacity=min(r['capacity_min'] for r in rows))
    return data


def groups(rows):
    data={'all':summary(rows)}
    for key in ('fresh','moving'):
        data[key]=summary([r for r in rows if r['group']==key])
    for key in ('smooth','patch'):
        data[key]=summary([r for r in rows if r['domain'].get('mode')==key and r['group']=='moving'])
    return data


def affected(r,k):
    # Removing exit can first change an exit. Removing reentry can only
    # change a later action within the same eligible window. No shortcut
    # applies to the availability estimate, which enters the first score.
    return k=='capacity' or (k=='hold' and r['exits']>0) or (k=='once' and r['reentries']>0)


def aggregate(rows):
    arms=('previous','current')+ABLATIONS
    metrics={'all':comparison(rows,arms)}
    for g in ('fresh','moving'):
        metrics[g]=comparison([r for r in rows if r['group']==g],arms)
    return metrics


def ablations(a,weights,source):
    full=json.loads((ROOT/'blind.json').read_text())
    if full['weights']!=weights:raise ValueError('Feedback changed since the independent evaluation')
    rows=full['rows']
    for expected,r in zip(source,rows,strict=True):
        if any(r[k]!=v for k,v in expected.items()):raise ValueError('Unexpected feedback inputs')
    variants={}
    with ProcessPoolExecutor(a.workers) as pool:
        for k in ABLATIONS:
            ids=[i for i,r in enumerate(rows) if affected(r,k)]
            tests=pool.map(partial(evaluate,ablate=k),[source[i] for i in ids])
            results={}
            for i,rr in zip(ids,tests,strict=True):
                results[name(rr)]={f:v for f,v in rr.items() if f not in source[i]}
            paired=[]
            for r in rows:
                alt=results.get(name(r),r)
                if (k=='hold' and alt['exits']) or (k=='once' and alt['reentries']):
                    raise ValueError('Intervention mask failed '+name(r))
                r[k]=alt['current']
                paired.append(dict(r,previous=r['current'],current=r[k]))
            variants[k]=dict(rerun=len(ids),versus_feedback=report(paired),trials=results)
            print(k,len(ids),variants[k]['versus_feedback']['current']['passed'],flush=True)
    if weights!=signatures(True):raise ValueError('Weights changed during ablation')
    save(ROOT/'ablation.json',dict(reference=REFERENCE,weights=weights,seeds=full['seeds'],
                                    cases=list(map(name,rows)),groups=aggregate(rows),variants=variants))


class FeedbackValidationTests(unittest.TestCase):
    def test_active_intervals(self):
        r=dict(transitions=[[2,'enter',.4],[4,'exit',.8],[6,'enter',.5],
                            [6,'forced',None],[10,'enter',.6]],checks=12,active_ticks=6)
        self.assertEqual(durations(r),[2,1,3])

    def test_holdout(self):
        source=independent()
        self.assertEqual(sum(r['group']=='fresh' for r in source),96)
        for mode in ('smooth','patch'):
            self.assertEqual(sum(r['group']=='moving' and r['domain']['mode']==mode for r in source),48)

    def test_published_pairs(self):
        path=ROOT/'blind.json'
        if not path.exists():self.skipTest('Independent evaluation pending')
        data=json.loads(path.read_text())
        self.assertEqual(data['weights'],signatures(True))
        self.assertEqual(data['seeds'],[SEED,SEED+1])
        for c,r in zip(independent(),data['rows'],strict=True):
            self.assertEqual(c,{k:r[k] for k in c})
            self.assertEqual(len(durations(r)),r['entries'])
            for event,k in (('enter','entries'),('exit','exits'),('forced','forced_exits')):
                self.assertEqual(r[k],sum(t[1]==event for t in r['transitions']))
            for k in ('previous','current'):
                m=r[k]
                self.assertEqual(m['front_abs_ms'],m['front_cap_ms']+m['front_neg_ms'])
                self.assertEqual(m['rear_abs_ms'],m['rear_cap_ms']+m['rear_neg_ms'])
        self.assertEqual(data['groups'],groups(data['rows']))

    def test_published_ablations(self):
        path=ROOT/'ablation.json'
        if not path.exists():self.skipTest('Ablations pending')
        data=json.loads(path.read_text())
        self.assertEqual(data['weights'],signatures(True))
        rows=json.loads((ROOT/'blind.json').read_text())['rows']
        self.assertEqual(data['cases'],list(map(name,rows)))
        for k in ABLATIONS:
            subset=data['variants'][k]
            self.assertEqual(set(subset['trials']),{name(r) for r in rows if affected(r,k)})
            self.assertEqual(subset['rerun'],len(subset['trials']))
            for r in rows:
                value=subset['trials'].get(name(r),r)
                self.assertEqual(len(durations(value)),value['entries'])
                if k=='once':self.assertEqual(value['reentries'],0)
                if k=='hold':self.assertEqual(value['exits'],0)
                r[k]=value['current']
        self.assertEqual(data['groups'],aggregate(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('reference','blind','ablation'))
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    cache=a.work/'feedback-reference.json'
    blind=a.split!='reference'
    weights=signatures(blind)
    inputs=independent()
    if blind:
        ref=json.loads(cache.read_text())
        if ref['weights']!=signatures(False) or ref['reference']!=REFERENCE:
            raise ValueError('Wrong baseline cache')
        source=ref['rows']
        for expected,r in zip(inputs,source,strict=True):
            if any(r[k]!=v for k,v in expected.items()):raise ValueError('Baseline mismatch '+name(r))
    else:source=inputs
    if a.split=='ablation':return ablations(a,weights,source)
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(evaluate if blind else reference,source):
            rows.append(row)
            if len(rows)%24==0:print(a.split,len(rows),flush=True)
    if weights!=signatures(blind):raise ValueError('Weights changed during run')
    data=dict(reference=REFERENCE,weights=weights,seeds=[SEED,SEED+1],rows=rows)
    if blind:
        ROOT.mkdir(exist_ok=True,parents=True)
        data['bootstrap']=dict(seed=916707,draws=5000)
        data['groups']=groups(rows)
        save(ROOT/'blind.json',data)
    else:
        save(cache,data)


if __name__=='__main__':main()
