"""Re-run paired Feedback and Settle trajectories, including failed comparison runs.

By default record all 15 former failures and 7 historical controls. --review
adds every independent outcome change plus a typical jointly passing case
per terrain family (upper median change in total support impulse). This
selection illustrates the evaluation and must not be used for pass rates.
Keep the rendered OEM geometry and media local.

python -m d1_mac.settle_replay .mac-cache/settle-film --review --workers 2
python -m d1_mac.settle_replay .mac-cache/settle-clips --only V24 NL38 V14 NL30 --workers 2
node d1_mac/power_replay_frames.cjs .mac-cache/settle-clips/D1-Settle.html .mac-cache/settle-frames --frames
ffmpeg -framerate 20 -i .mac-cache/settle-frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Settle.mp4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path

from .grip_feedback import Feedback
from .grip_settle import Settle, signatures
from .settle_cases import GUARDS, WINDOW
from .joint_replay import read, recorded
from .power_replay import build
from .wide_replay import verify

def baseline():
    new = read('stair_feedback/blind.json')['rows']
    old = read('stair_feedback/history.json')['rows']
    def name(r):
        return ('L' if r['group']=='fresh' else 'V')+str(r['index'])
    lost = [name(c) for c in new if c['previous']['passed'] and not c['current']['passed']]
    if len(lost)!=15 or 'V24' not in lost:
        raise ValueError('Changed Feedback archive')
    lookup = {name(c):c for c in new}
    lookup.update({'Old-'+r['label']:r for r in old if 'Old-'+r['label'] in GUARDS})
    keys = ['V24'] + [k for k in lost if k!='V24'] + GUARDS
    return {k:dict(lookup[k],index=k,command=lookup[k]['start'],
                   previous=lookup[k]['current'],current=None) for k in keys}


def load(split):
    data=read('stair_settle/'+split+'.json')
    if data['reference']!='9422ef8' or data['weights']!=signatures():
        raise ValueError('Changed strategy or reference in '+split)
    return data['rows']


def select(args):
    pool=baseline()
    names=list(pool)
    if not args.previous_only:
        paired={r['name']:r for r in load('focus')}
        if set(paired)!=set(pool):
            raise ValueError('Mismatch in the historical sets')
        for k,c in pool.items():
            r=paired[k]
            if any(r[j]!=c[j] for j in ('domain','start','end','onset_s','duration_s')):
                raise ValueError('Mismatched physical inputs for '+k)
            verify(k,c['previous'],r['previous'])
            pool[k]=dict(r,index=k,command=r['start'])
    if args.review or (args.only and any(k.startswith('N') for k in args.only)):
        if args.previous_only:raise ValueError('Use --previous-only on historical cases only')
        rows=load('blind')
        for r in rows:
            k=r['name']
            if k in pool:raise ValueError('Duplicate trial '+k)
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


def timeline(samples,expected):
    """Check policy transitions and post-exit loads from the controller observation."""
    starts=[]
    ends=[]
    repeats=0
    entered=False
    for i,f in enumerate(samples):
        if not f['phaseWindow']:entered=False
        if f['switchEvent']=='enter':
            starts.append(i)
            repeats+=int(entered)
            entered=True
        elif f['switchEvent']=='exit':
            ends.append(i)
        f.update(entryNo=len(starts),exitNo=len(ends),postExit=bool(ends and i-ends[-1]<WINDOW))
    # Same event-weighted audit as settle_cases. Early re-entry does not censor
    # the load observations. The shaded chart displays the union of the windows.
    ticks=[i for k in ends for i in range(k,min(k+WINDOW,len(samples)))]
    jumps=[abs(samples[i]['decisionShare']-samples[i-1]['decisionShare']) for i in ticks
           if i and samples[i]['decisionShare'] is not None and samples[i-1]['decisionShare'] is not None]
    stats=dict(entered=len(starts),exits=len(ends),reentries=repeats,
               forced=sum(f['switchEvent']=='forced' for f in samples),
               rapid=sum(any(e<k<=e+WINDOW for k in starts) for e in ends),
               frames=len(ticks),unloaded=sum(samples[i]['decisionShare'] is None for i in ticks),
               transitions=len(jumps),total_jump=sum(jumps),max_jump=max(jumps,default=0.),
               active=sum(f['recovering'] for f in samples),checks=sum(f['phaseWindow'] for f in samples),
               changes=sum(f['phaseChanged'] for f in samples),entry_ticks=starts,release_ticks=ends)
    if expected is not None:
        for k,v in stats.items():
            if v!=expected[k] and not (isinstance(v,float) and math.isclose(v,expected[k],abs_tol=1e-8)):
                raise ValueError((k,v,expected[k]))
    return stats


def capture(case,version,actor=None,observe=None):
    current=version=='current'
    if actor is None:actor=Settle if current else Feedback
    settled=issubclass(actor,Settle)
    empty=dict(reserveWindow=False,instability=0.,frontContact=0.,rearContact=0.,
               recovering=False,phaseWindow=False,phaseChanged=False,
               settleAge=0,settleRelease=False,capacity=0.,switchEvent='',entryNo=0,exitNo=0,
               postExit=False,decisionShare=None)
    if settled:empty.update(settleReady=0.)
    samples=[empty]*(1+case['domain']['delay'])

    class Meter(actor):
        def step(self,body,speed,edges,delta,axle,force):
            before=bool(self.in_recovery)
            u=super().step(body,speed,edges,delta,axle,force)
            active=bool(self.in_recovery)
            switch='' if before==active else 'enter' if active else 'exit' if self.checked else 'forced'
            old=samples[-1]
            age=old['settleAge']+1 if active else 0
            diff=[abs(x-y) for x,y in zip(u,self.applied_margin,strict=True)]
            for i,support in enumerate(self.contact_phase):
                if support==0 and max(diff[3*i:3*i+3])>1e-9:
                    raise ValueError('Unloaded axle corrected in '+case['index'])
            lf,lr=sum(force[:2]),sum(force[2:])
            info=dict(reserveWindow=bool(self.braking>=.01 and self.coord_gain>0.),
                      decisionShare=float(lf/(lf+lr)) if lf+lr>=56 else None,
                      phaseWindow=bool(self.checked),phaseChanged=bool(max(diff)>1e-9),
                      instability=float(self.instability),recovering=active,
                      frontContact=float(self.contact_phase[0]),rearContact=float(self.contact_phase[1]),
                      settleAge=age,settleRelease=False,switchEvent=switch,capacity=float(self.capacity))
            if settled:
                info.update(settleRelease=bool(self.settle_release),settleReady=float(self.settle_ready))
                if self.settle_age!=age:raise ValueError('Duration mismatch in '+case['index'])
            if observe is not None:info.update(observe(self))
            samples.append(info)
            return u

    Meter.__name__=actor.__name__
    ref=case[version]
    row=json.loads(recorded(case,Meter,ref))
    events=case['after' if current else 'before'] if case['current'] is not None else None
    row['settleStats']=timeline(samples[1+case['domain']['delay']:],events)
    frames=row['frames']
    edges=frames[0]['profile']
    rises=[x for (a,b),(x,z) in zip(edges,edges[1:]) if x==a and z>b]
    for f,s in zip(frames,samples,strict=True):
        f.update(s)
        f['speedWindow']=rises[0]-.5<=f['x']<=rises[-1]+.5
    commands=[f['request'] for f in frames if f['reserveWindow']]
    stats=dict(frames=len(commands),wheel_cap_ms=20*sum(max(v[2],v[5])>=4.99 for v in commands))
    for axle,k in [('front',2),('rear',5)]:
        for tag,sign in [('cap',1),('neg',-1)]:
            stats[axle+'_'+tag+'_ms']=20*sum(sign*v[k]>=4.99 for v in commands)
        stats[axle+'_abs_ms']=stats[axle+'_cap_ms']+stats[axle+'_neg_ms']
        stats[axle+'_gap']=sum(5.-abs(v[k]) for v in commands)/len(commands) if commands else 5.
    row.update(speedRMSE=ref['speed_rmse_mps'],reserveStats=stats)
    errors=sorted(abs(f['forwardSpeed']-f['setpoint']) for f in frames if f['speedWindow'])
    q=.95*(len(errors)-1)
    checks=dict(stats,peak_error_mps=errors[-1],
                p95_mps=errors[math.floor(q)]*(1-q%1)+errors[math.ceil(q)]*(q%1),
                speed_rmse_mps=math.sqrt(sum(x*x for x in errors)/len(errors)))
    for key,value in checks.items():
        if not math.isclose(value,ref[key],abs_tol=1e-8):
            raise ValueError((case['index'],key,value,ref[key]))
    return json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'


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
        load('focus')  # Detect a policy change while workers were running.
        build(None,pair,a.out/'D1-Settle.html',baseline='9422ef8')


if __name__=='__main__':main()
