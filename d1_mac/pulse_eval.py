"""Write-once independent comparison, after both policies and evaluation code are sealed."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib,json,sys,time
import numpy as np
from .pulse_policy import ROOT,initial
from .pulse_trial import run,courses
from .pulse_fit import save
from .tack_trim_eval import digest as old,read as archive,actor,trial

SIZES={'test':60,'stress':30}
ARMS=('pulse','prior','blind','no_com','no_wheel','motor','tack')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def digest():
    src=[Path(__file__).with_name('pulse_'+k+'.py') for k in
         ('trial','kinematics','policy','balance','balance_fit','course','fit','env','eval')]
    src+=[ROOT/(k+'.json') for k in ('actor','policy','kinematics','training','candidates','balance_fit')]
    src+=[ROOT.parent.parent/n for n in ('step_env.py','jump_vision.py','drive_server.py','visual_model.py','p0_meter.py','jump_motor.py')]
    src.append(ROOT.parent/'jump_power/motor.json')
    return dict(tack=old(),sha={str(f.relative_to(ROOT.parent.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in src})


def simulate(row,mode,trace=None):
    return run(row,initial() if mode=='prior' else read('actor'),mode,trace,True)


def paired(row):
    return dict(scene=row,runs={m:simulate(row,m) for m in ARMS})


def historic(g):
    r=trial(g['scene'],actor('tack'))
    assert r==g['runs']['tack']
    return [r['name'],r['state']]


def describe(rows):
    result={}
    n=len(rows)
    idx=np.random.default_rng(645376).integers(n,size=(5000,n))
    def compare(a,b):
        return [round(float(x),4) for x in np.percentile((np.array(a)-np.array(b))[idx].mean(axis=1),[2.5,97.5])]
    for arm in ARMS:
        main=[g['runs']['pulse'] for g in rows]
        runs=[g['runs'][arm] for g in rows]
        wins=sum(a['fast'] and not b['fast'] for a,b in zip(main,runs))
        losses=sum(b['fast'] and not a['fast'] for a,b in zip(main,runs))
        ok=[r for r in runs if r['fast']]
        speeds=[v['speed'] for r in ok for v in r['rails']]
        shared=[(a,b) for a,b in zip(main,runs) if a['passed'] and b['passed']]
        costs={}
        if shared:
            k=np.random.default_rng(7532).integers(len(shared),size=(5000,len(shared)))
            for key in ('joules','t','peakW','tilt'):
                vs=np.array([[r['end'][key] if key!='tilt' else np.degrees(r['peak']) for r in pair] for pair in shared])
                costs[key]=dict(pulse=vs[:,0].mean(),other=vs[:,1].mean(),
                                ci=np.percentile((vs[:,0]-vs[:,1])[k].mean(axis=1),[2.5,97.5]).tolist())
        result[arm]=dict(n=n,states=Counter(r['state'] for r in runs),passed=sum(r['passed'] for r in runs),
                         fast=len(ok),wins=wins,losses=losses,ci=compare([int(r['fast']) for r in main],[int(r['fast']) for r in runs]),
                         speeds=[min(speeds),float(np.mean(speeds)),max(speeds)] if speeds else [],
                         common=len(shared),cost=costs)
    return result


def main(stage):
    if stage=='history':
        with ProcessPoolExecutor(4) as pool:
            values=list(pool.map(historic,archive('history')['rows']))
        save('history.json',values)
        print(Counter(s for _,s in values))
        return
    stamp=digest()
    assert stamp['tack']==archive('lock')
    if stage=='lock':
        assert not (ROOT/'lock.json').exists()
        assert not any((ROOT/(name+'.json')).exists() for name in SIZES)
        save('lock.json',stamp)
        return
    assert stamp==read('lock')
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(7) as pool:
        for i,g in enumerate(pool.map(paired,courses(stage,SIZES[stage])),1):
            rows.append(g)
            if i%5==0:print(stage,i,round(time.monotonic()-start,1),flush=True)
    assert stamp==digest()
    stats=describe(rows)
    save(stage+'.json',dict(lock=stamp,stats=stats,rows=rows))
    print(stage,[(a,v['passed'],v['fast']) for a,v in stats.items()],flush=True)
    if stage=='stress':
        prev=read('test')
        assert prev['lock']==stamp
        rows=prev['rows']+rows
        groups={str(k):describe([r for r in rows if len(r['scene']['sequence'])==k]) for k in (1,3,4)}
        save('summary.json',dict(total=describe(rows),groups=groups))
        save('failures.json',[dict(name=g['scene']['name'],mode=k,**r) for g in rows for k,r in g['runs'].items() if not r['fast']])


if __name__=='__main__':
    for stage in sys.argv[1:]:main(stage)
