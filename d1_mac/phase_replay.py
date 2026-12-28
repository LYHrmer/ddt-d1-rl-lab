r"""Replay D1 from rest with the previous full Margin and the new Phase policy.

After building the driving site, from the repository root:
out=.mac-cache/phase-film
node d1_mac/grip_replay.mjs "$site" "$out/web" --phase-all
python -m d1_mac.phase_replay "$out" --workers 2 --review --web "$out/web"

The default native selection contains all 27 regressions introduced by
eb06ba8. --all includes the other 60 failures. --review adds newly lost
cases, gains over both earlier versions, and held-out comparisons.
Recorded order and case names never enter either controller.

To render the four film episodes with power_replay_frames.cjs:
node d1_mac/grip_replay.mjs "$site" "$out/rh6" --phase-extra marginFresh:6
python -m d1_mac.phase_replay "$out/focus" --only CL48 NV43 HV10 --web "$out/rh6"
node d1_mac/power_replay_frames.cjs "$out/focus/D1-Phase.html" "$out/frames" --frames
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import repeat
import json
import math
from pathlib import Path

from .grip_margin import Margin
from .joint_replay import read, recorded
from .phase_cases import ROOT
from .power_replay import build
from .wide_replay import verify


def label(r):
    batch = {'transfer':'T','confirmation':'C','blind':'','unseen':'N',
             'independent':'H','replicate':'R','validation':'F'}
    road = {'brake':'B','moving':'V','fresh':'L'}
    return batch[r['batch']] + road[r['group']] + str(r['index'])


def review(pool,regressions):
    # Retain all regressions first. Also show where the correction
    # improves over the wheel-only ablation, not just the last release.
    names = list(regressions)
    for key,r in pool.items():
        old,now = r['previous']['passed'],r['current']['passed']
        if old!=now and (old or not r['wheel']['passed'] or r['batch']=='validation'):
            names.append(key)
    # In each unseen surface family include a pair where both policies
    # passed, near the median of the change in tracking error.
    for group in ('fresh','moving'):
        rows = [k for k,r in pool.items() if r['batch']=='validation' and r['group']==group
                and r['previous']['passed'] and r['current']['passed']]
        if rows:
            rows.sort(key=lambda k:pool[k]['current']['speed_rmse_mps']-pool[k]['previous']['speed_rmse_mps'])
            names.append(rows[len(rows)//2])
    return list(dict.fromkeys(names))


def paired_rows(split):
    report = read('stair_phase/'+split+'.json')
    signature = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in ('policy.json','risk.json')}
    if report['reference']!='eb06ba8' or report['weights']!=signature:
        raise ValueError('Previous release or phase weights changed since '+split)
    return report['rows']


def cases(args):
    old = [c for part in ('archive','blind','replication')
           for c in read('stair_margin/'+part+'.json')['rows']]
    paired = [None]*len(old) if args.previous_only else paired_rows('archive')
    pool = {}
    regressions = []
    failures = []
    for c,r in zip(old,paired,strict=True):
        key = label(c)
        if key in pool:
            raise ValueError('Duplicate '+key)
        if r is None:
            r = dict(c,previous=c['current'],current=None)
        else:
            if any(c[k]!=r[k] for k in ('batch','group','index','domain','start','end','onset_s','duration_s')):
                raise ValueError('Different comparison inputs for '+key)
            verify(key,r['previous'],c['current'])
        pool[key] = dict(r,index=key,command=r['start'])
        if not c['current']['passed']:
            failures.append(key)
            if c['previous']['passed']:
                regressions.append(key)
    if len(failures)!=87 or len(regressions)!=27 or regressions[:2]!=['CL48','NV43']:
        raise ValueError('Unexpected eb06ba8 archive')
    names = args.only or (failures if args.all else regressions) + args.extra
    if len(set(names))!=len(names):
        raise ValueError('Choose distinct episodes')
    if args.review or any(k.startswith('F') for k in names):
        for c in paired_rows('blind'):
            key = label(c)
            if key in pool or c['batch']!='validation':
                raise ValueError('Unexpected validation case '+key)
            pool[key] = dict(c,index=key,command=c['start'])
    if args.review:
        names = review(pool,regressions)
    return [pool[k] for k in names]


def capture(case,version):
    if version=='previous':
        actor = Margin
    else:
        from .grip_phase import Phase
        actor = Phase
    # Frame zero precedes any action. During the initial command delay,
    # the grip controller is reset rather than called by the simulator.
    initial = dict(reserveWindow=False)
    if version=='current':
        gates = read('stair_phase/policy.json')['gates']
        initial.update(instability=0.,frontContact=0.,rearContact=0.,recovering=False,
                       phaseWindow=False,phaseChanged=False,phaseGate=gates[0])
    samples = [initial]*(case['domain']['delay']+1)

    class Meter(actor):
        def step(self,body,speed,edges,delta,axle,force):
            u = super().step(body,speed,edges,delta,axle,force)
            info = dict(reserveWindow=bool(self.braking>=.01 and self.coord_gain>0.))
            if version=='current':
                delta_cmd = [abs(x-y) for x,y in zip(u,self.applied_margin,strict=True)]
                for i,confidence in enumerate(self.contact_phase):
                    if not confidence and max(delta_cmd[3*i:3*i+3])>1e-10:
                        raise ValueError('Unloaded axle correction for '+case['index'])
                info.update(instability=float(self.instability),recovering=bool(self.recovering),
                            phaseWindow=bool(info['reserveWindow'] and body[0]>0.),
                            phaseGate=gates[int(self.risk_pair[1]>self.risk_pair[0])],
                            phaseChanged=bool(max(delta_cmd)>1e-10),
                            frontContact=float(self.contact_phase[0]),rearContact=float(self.contact_phase[1]))
            samples.append(info)
            return u

    Meter.__name__ = actor.__name__
    ref = case[version]
    row = json.loads(recorded(case,Meter,ref))
    frames = row['frames']
    profile = frames[0]['profile']
    rises = [x for (x0,h0),(x,h) in zip(profile,profile[1:]) if x==x0 and h>h0]
    for f,sample in zip(frames,samples,strict=True):
        f.update(sample)
        f['speedWindow'] = rises[0]-.5<=f['x']<=rises[-1]+.5
    commands = [f['request'] for f in frames if f['reserveWindow']]
    stats = dict(frames=len(commands),wheel_cap_ms=20*sum(max(v[2],v[5])>=4.99 for v in commands))
    for axle,k in [('front',2),('rear',5)]:
        for tag,sign in [('cap',1),('neg',-1)]:
            stats[axle+'_'+tag+'_ms'] = 20*sum(sign*v[k]>=4.99 for v in commands)
        stats[axle+'_abs_ms'] = stats[axle+'_cap_ms'] + stats[axle+'_neg_ms']
        stats[axle+'_gap'] = sum(5.-abs(v[k]) for v in commands)/len(commands) if commands else 5.
    row.update(speedRMSE=ref['speed_rmse_mps'],reserveStats=stats)
    errors = sorted(abs(f['forwardSpeed']-f['setpoint']) for f in frames if f['speedWindow'])
    q = .95*(len(errors)-1)
    checks = dict(stats,peak_error_mps=errors[-1],
                  p95_mps=errors[math.floor(q)]*(1-q%1)+errors[math.ceil(q)]*(q%1),
                  speed_rmse_mps=math.sqrt(sum(x*x for x in errors)/len(errors)))
    for key,value in checks.items():
        if not math.isclose(value,ref[key],abs_tol=1e-8):
            raise ValueError((case['index'],key,value,ref[key]))
    if version=='current':
        if not math.isclose(max(f['instability'] for f in frames),case['peak_risk'],abs_tol=1e-8):
            raise ValueError('Risk does not match the report for '+case['index'])
        if sum(f['recovering'] for f in frames)!=case['interventions'] or bool(case['mode'])!=bool(case['interventions']):
            raise ValueError('Different correction window for '+case['index'])
    return json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out',type=Path)
    p.add_argument('--web',type=Path)
    p.add_argument('--workers',type=int,default=1)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--only',nargs='+')
    selection.add_argument('--all',action='store_true')
    selection.add_argument('--review',action='store_true')
    p.add_argument('--extra',nargs='+',default=[])
    policy = p.add_mutually_exclusive_group()
    policy.add_argument('--previous-only',action='store_true')
    policy.add_argument('--current-only',action='store_true')
    args = p.parse_args()
    if args.extra and (args.only or args.review):
        p.error('Use --extra alone or with --all')
    if args.review and args.previous_only:
        p.error('--review requires the paired reports')
    args.out.mkdir(parents=True,exist_ok=True)
    selected = cases(args)
    pair = [args.out/'old.json',args.out/'new.json']
    with ProcessPoolExecutor(args.workers) as pool:
        for path,version in zip(pair,('previous','current')):
            if args.previous_only and version=='current' or args.current_only and version=='previous':
                continue
            with path.open('w') as f:
                f.writelines(pool.map(capture,selected,repeat(version)))
    if not args.previous_only:
        web = [args.web/'old.json',args.web/'new.json'] if args.web else None
        build(None,pair,args.out/'D1-Phase.html',baseline='eb06ba8',web=web)


if __name__=='__main__':main()
