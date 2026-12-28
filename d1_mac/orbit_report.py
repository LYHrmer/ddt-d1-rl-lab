"""Build a compact matched report without including private paths or rendered meshes."""
from pathlib import Path
from argparse import ArgumentParser
import json
from collections import Counter
from statistics import mean
from . import test_sense_regression as s
from .orbit_policy import ROOT
from .orbit_eval import fingerprint
from .select_phase import save

PRIOR=ROOT.parent/'stair_sense'


def crowd(root,engine):
    episodes=[]
    for suite,_,_ in s.base.SUITES:
        episodes.extend(dict(json.loads(line),suite=suite)
                        for line in (root/f'{engine}-{suite}.jsonl').read_text().splitlines())
    rows=[x for x in s.base.table('crowd.csv')[0] if x['engine']==engine]
    for old,r in zip(rows,episodes,strict=True):
        s.counts(r)
        r.update(goalX=r['goal']['x'],goalY=r['goal']['y'])
        keys=('suite','seed','dt','challenge','kind','peopleReact','goalX','goalY')
        if r['mode']!='density' or r['engine']!=engine or any(str(r[k])!=old[k] for k in keys):
            raise ValueError('Changed pedestrian cases')
    fields=('suite','seed','dt','challenge','kind','state','success','seconds','minGap','envelopeOK')
    return dict(n=len(rows),arrived=sum(x['success'] for x in episodes),
                collisions=sum(x['state']=='collision' for x in episodes),
                min_gap=min(x['minGap'] for x in episodes),
                rows=[{k:r[k] for k in fields} for r in episodes])


def report(root,arc=False,out=None):
    target=ROOT
    if arc:
        from .arc_eval import digest,ROOT as target
        snapshots=digest()
        if snapshots!=s.read(target/'lock.json'):
            raise ValueError('Unfrozen models')
    else:
        snapshots=fingerprint()
    for stage in ('native','web','circuit','ramps','nav-native','nav-wasm','recheck'):
        if s.read(root/(stage+'-version.json'))!=(fingerprint() if stage=='recheck' else snapshots):
            raise RuntimeError('Inconsistent version '+stage)
    prior=s.read(PRIOR/'regression.json')
    web=s.web_records(root,'arc' if arc else 'orbit')
    native=s.read(root/'native.json')
    native['terrain']=s.read(root/'sweep-native.json')['rows']
    stages=dict()
    power=s.verified(s.base.HERE/'results/jump_power/paired.json',s.POWER_PAIRS)
    for engine,data in (('native',native),('wasm',web)):
        route=data['routes']
        before=([r for r in prior['native_pair']['rows'] if r['test']=='route']
                if engine=='native' else prior['wasm']['route']['rows'])
        for row,old,spec in zip(route,before,s.terrain.scenarios(),strict=True):
            if old['route']!=spec['name']:
                raise ValueError('Changed fixed course')
            row.update(route=spec['name'],previous=old['current']['passed'])
        steps=data['terrain']
        jump={}
        for key in s.impact_eval.SUITES:
            if not key.startswith(engine+'_'):
                continue
            result=s.read(root/'pairs'/(key+'_current.json'))
            rows=result['rows']
            jump[key]=dict(current=result['summary'],previous=prior['jump'][key]['current'],
                           failures=[dict(r,i=i) for i,r in enumerate(rows)
                                     if not r['passed'] or r['settleS']>=.4],
                           rows=rows)
            if key==engine+'_eval':
                jump[key]['saving']=s.reduction(rows,power[engine]['previous']['rows'])
        stages[engine]=dict(fixed=dict(rows=route,states=dict(Counter(r['terminal'] for r in route)),
                                       previous=sum(r['previous'] for r in route)),
                            sweep=dict(rows=steps,passed=sum(r['passed'] for r in steps),
                                       active4=sum(r['passed'] and r['active']==4 for r in steps)),
                            sprint=data['sprint']['records'],crowd=crowd(root,engine),jump=jump,
                            choices=s.read(root/(engine+'-choices.json')))
    stages['wasm']['slopes']=web['slopes']
    ramps=s.read(root/'ramps.json')
    grouped={}
    for group in ('fresh','moving','all'):
        grouped[group]={}
        for policy in ('previous','current'):
            rows=[r[policy] for r in ramps if group=='all' or r['group']==group]
            grouped[group][policy]=dict(n=len(rows),passed=sum(r['passed'] for r in rows),
                  active4=sum(r['passed'] and r['active_steps']==4 for r in rows),
                  states=dict(Counter(r['state'] for r in rows)),
                  support_Ns=mean(r['upward_Ns'] for r in rows if r['passed']))
    circuit=s.read(root/'circuit.json')
    prev=[r for r in s.read(PRIOR/'circuit.json')['rows'] if r['policy']=='sense']
    if [(r['layout'],r['speed']) for r in circuit]!=[(r['layout'],r['speed']) for r in prev]:
        raise ValueError('Unmatched mixed course')
    checked=s.read(root/'recheck.json')
    if len(set(checked))!=72:
        raise ValueError('Missing detector rechecks')
    result=dict(weights=snapshots,prior='d5b6097',**stages,unchanged_after_guard=checked,
                ramps=dict(groups=grouped,rows=ramps),
                circuit=dict(previous=sum(r['completed'] for r in prev),
                             current=sum(r['completed'] for r in circuit),rows=circuit))
    before=root/'circuit-unguarded.json'
    if before.exists():
        result['circuit']['before_guard']=s.read(before)
    for engine,d in stages.items():
        print(engine,d['fixed']['states'],d['sweep']['passed'],d['sweep']['active4'],
              d['sprint'][-1]['cruise_mps'],d['crowd']['arrived'],d['crowd']['collisions'])
    print('ramps',grouped['all'],'circuit',result['circuit']['current'])
    if arc:
        result.update(prior='8d25c46',baseline='Orbit',reference='Sense for previous columns')
    save(out if out is not None else target/'regression.json',result)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--arc',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    report(args.root,args.arc,args.out)
