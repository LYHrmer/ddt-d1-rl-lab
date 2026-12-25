"""Native command ramps, common-riser comparisons and action ablations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_brake import Transfer
from .grip_coord import Coordinated, Joint, load, option
from .grip_coord_action import ROOT
from .grip_train import run
from .grip_load_train import road
from .train_coord import archive, random_cases, ramp
from .test_grip_wide import summary

SEED=158937
CONFIRM=610435


def commands():
    for r in archive():
        yield {k:v for k,v in r.items() if k not in ('adaptive','wide')}
    for moving in (False,True):
        yield from random_cases(SEED+int(moving),64,moving)


def confirmation():
    for moving in (False,True):
        yield from random_cases(CONFIRM+int(moving),64,moving)


def evaluate(c,version):
    d=c['domain']
    def actor(_):
        if version=='previous':
            return Transfer()
        if version=='steady_only':
            return Joint()
        return Coordinated(ablate=None if version=='current' else version)

    return run((d,c['start'],True,False), controller=actor, schedule=partial(ramp,c),
               road=road(d), audit=True, stage_detail=True)


def compare(rows,baseline='previous'):
    # Use exactly the same pair and same-riser criteria as the steady controller.
    cases=[dict(index=r['index'],previous=r[baseline],current=r['current']) for r in rows]
    result=summary(cases)
    if baseline!='previous':
        result[baseline]=result.pop('previous')
    return result


def screen_audit(rows):
    """Report any disagreements between a cloned MuJoCo state and a full replay."""
    development=json.loads((ROOT/'training.json').read_text())['development']
    archive_rows={r['index']:r for r in development if r['group']=='brake'}
    tree,_=load()
    disagreements=[]
    for r in rows:
        trial=archive_rows[r['index']]
        action=option(tree,trial['x']) if trial['x'] is not None else 0
        passed=bool(trial['values'][action][0])
        if passed!=r['current']['passed']:
            disagreements.append(dict(index=r['index'],action=action,screened_pass=passed,
                                      from_rest=r['current']['state']))
    return dict(count=len(rows),disagreements=disagreements)


def publish(out,rows):
    out.mkdir(exist_ok=True,parents=True)
    groups={group:compare([r for r in rows if r['group']==group]) for group in ('brake','fresh','moving')}
    if len(rows)!=176 or groups['brake']['previous']['passed']!=37:
        raise ValueError('Did not recover the previous release')
    audit=screen_audit([r for r in rows if r['group']=='brake'])
    print('Cached vs full replay:',audit,flush=True)
    (out/'transfer.json').write_text(json.dumps(dict(reference='d90ff48',seed=SEED,screen_audit=audit,groups=groups,rows=rows),
                                                separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(groups,indent=2),flush=True)


class CheckCoord(unittest.TestCase):
    def test_reset(self):
        a=Coordinated()
        a.entry=[1.]
        a.choice=a.coord_count=2
        a.coord_gain=.5
        a.reset()
        self.assertIsNone(a.choice)
        self.assertIsNone(a.entry)
        self.assertEqual(a.coord_gain,0.)
        self.assertEqual(a.coord_count,0)

    def test_constant(self):
        a=Coordinated()
        old=Joint()
        for speed in [.48,.48,.50,.60,.72]:
            args=(np.array([speed,.50,speed-.50,.03,.04]),.50,[(.081,.08)],np.zeros(6),(.56,.56),[10.,10.,95.,95.])
            np.testing.assert_array_equal(old.step(*args),a.step(*args))
            self.assertEqual(a.coord_count,0)

    def test_selection(self):
        from .select_coord import fit
        tree,weights=load()
        expected=json.loads((ROOT/'training.json').read_text())['development']
        self.assertEqual(tree,fit([row for row in expected if row['x'] is not None]))
        for row in expected:
            if row['x'] is None:
                self.assertEqual(len(set(map(tuple,row['values']))),1)
                continue
            idx=option(tree,row['x'])
            self.assertTrue(0<=idx<len(weights))

    def test_full_replay(self):
        record=json.loads((ROOT/'transfer.json').read_text())
        archived=[r for r in record['rows'] if r['group']=='brake']
        self.assertEqual(screen_audit(archived),record['screen_audit'])
        self.assertEqual(record['groups']['brake'],compare(archived))
        self.assertEqual(len(record['groups']['brake']['fixed']),11)
        cases=list(commands())
        blind=list(confirmation())
        self.assertTrue(set(r['start'] for r in cases).isdisjoint(r['start'] for r in blind))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--save-baseline',type=Path)
    p.add_argument('--use-baseline',type=Path)
    p.add_argument('--ablate',action='store_true')
    p.add_argument('--confirm',action='store_true',help='Run two unused post-selection seed blocks')
    args=p.parse_args()
    if args.confirm and (args.ablate or args.use_baseline or args.save_baseline):
        p.error('Confirmation always runs both policies from rest')
    cases=list(confirmation() if args.confirm else commands())
    rows=[c.copy() for c in cases]
    if args.use_baseline:
        cached=json.loads(args.use_baseline.read_text())
        if cached['cases']!=cases:
            raise ValueError('Different command list')
        for r,old in zip(rows,cached['previous'],strict=True):
            r['previous']=old
    if args.ablate:
        rows=json.loads((args.out/'transfer.json').read_text())['rows']
        for c,r in zip(cases,rows,strict=True):
            if any(r[k]!=v for k,v in c.items()):
                raise ValueError('Changed evaluation commands')
        rows=rows[48:]
    versions=('steady_only','phase','drive') if args.ablate else ('previous','current')
    with ProcessPoolExecutor(args.workers) as pool:
        for k in versions:
            if k in rows[0]:
                continue
            results=pool.map(partial(evaluate,version=k),rows)
            for i,(r,tr) in enumerate(zip(rows,results,strict=True)):
                r[k]=tr
                if i%24==23:print(k,i+1,flush=True)
            if k=='previous' and not args.confirm:
                for r,prev in zip(rows[:48],archive(),strict=True):
                    if r[k]!=prev['wide']:
                        raise ValueError(('Changed baseline',r['index']))
                if args.save_baseline:
                    args.save_baseline.write_text(json.dumps(dict(cases=cases,previous=[r[k] for r in rows])))
                    return
    if args.confirm:
        groups={g:compare([r for r in rows if r['group']==g]) for g in ('fresh','moving')}
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/'confirmation.json').write_text(json.dumps(dict(seed=CONFIRM,groups=groups,rows=rows),
                                                          separators=(',',':'),allow_nan=False)+'\n')
    elif not args.ablate:
        publish(args.out,rows)
    else:
        groups={g:{v:compare([r for r in rows if r['group']==g],v) for v in versions}
                for g in ('fresh','moving')}
        (args.out/'ablation.json').write_text(json.dumps(dict(seed=SEED,groups=groups,rows=rows),
                                                       separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
