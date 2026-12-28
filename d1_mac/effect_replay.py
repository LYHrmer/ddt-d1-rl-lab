"""Pair Settle and Effect with the same initial conditions and command history.

By default include all eight historical falls and the eight guard cases. --review
adds every independent change of pass status, plus the upper median support
impulse change among jointly passing trials for each surface family. These are
illustrations, not a substitute for the independent evaluation.

python -m d1_mac.effect_replay .mac-cache/effect-film --review --workers 2
python -m d1_mac.effect_replay .mac-cache/effect-clips --only V12 NL27 V14 NL30 EL5 --workers 2
node d1_mac/power_replay_frames.cjs .mac-cache/effect-clips/D1-Effect.html .mac-cache/effect-frames --frames
ffmpeg -framerate 20 -i .mac-cache/effect-frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Effect.mp4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from .effect_cases import HARD, GUARDS, archive, independent, KEYS
from .grip_settle import Settle
from .joint_replay import read
from .power_replay import build
from .settle_replay import capture as record


def load(split):
    from .grip_effect import signatures
    data=read('stair_effect/'+split+'.json')
    if data['reference']!='6aef55b' or data['weights']!=signatures():
        raise ValueError('Changed strategy or reference in '+split)
    return data['rows']


def select(args):
    prior=archive()
    names=HARD+GUARDS
    pool={}
    if args.previous_only:
        if args.review:raise ValueError('Use --previous-only on historical cases only')
        for k in names:
            c=prior[k]
            pool[k]=dict(c,index=k,command=c['start'],previous=c['prior'],current=None)
    else:
        focus=load('focus')
        if len(focus)!=len(names) or {r['name'] for r in focus}!=set(names):
            raise ValueError('Unexpected historical cases')
        for r in focus:
            k=r['name']
            c=prior[k]
            if any(c[j]!=r[j] for j in KEYS) or r['previous']!=c['prior'] or r['before']!=c['events']:
                raise ValueError('Mismatched historical input or Settle result for '+k)
            pool[k]=dict(r,index=k,command=r['start'])
    if args.review or (args.only and not args.previous_only and any(k not in pool for k in args.only)):
        rows=load('blind')
        for r,c in zip(rows,independent(),strict=True):
            k=r['name']
            if k in pool or any(c[j]!=r[j] for j in (*KEYS,'name')):
                raise ValueError('Duplicate trial or wrong independent input for '+k)
            pool[k]=dict(r,index=k,command=r['start'])
            if r['previous']['passed']!=r['current']['passed']:names.append(k)
        for group in ('fresh','moving'):
            common=[r for r in rows if r['group']==group and r['current']['passed'] and r['previous']['passed']]
            if common:
                common.sort(key=lambda r:r['current']['upward_Ns']-r['previous']['upward_Ns'])
                names.append(common[len(common)//2]['name'])
    if args.only:names=args.only
    if len(set(names))!=len(names):raise ValueError('Duplicate IDs')
    return [pool[k] for k in names]


def observe(actor):
    if not actor.checked:return {}
    return dict(effectValue=float(actor.effect_value),effectGain=float(actor.effect_gain),
                effectLag=float(actor.effect_lag))


def capture(case,version):
    if version=='previous':return record(case,version,Settle)
    from .grip_effect import Effect
    return record(case,version,Effect,observe)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--previous-only',action='store_true')
    choice=p.add_mutually_exclusive_group()
    choice.add_argument('--review',action='store_true')
    choice.add_argument('--only',nargs='+')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cases=select(a)
    pair=[a.out/'old.json',a.out/'new.json']
    with ProcessPoolExecutor(a.workers) as pool:
        for f,version in zip(pair,('previous','current')):
            if a.previous_only and version=='current':break
            with f.open('w') as stream:
                stream.writelines(pool.map(capture,cases,repeat(version)))
    if not a.previous_only:
        load('focus')
        build(None,pair,a.out/'D1-Effect.html',baseline='6aef55b')


if __name__=='__main__':main()
