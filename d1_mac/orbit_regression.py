"""Re-run the independent platform tests, with Orbit wired into each driver."""
from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
from . import test_sense_regression as suites
from . import sense_circuit as circuit
from .orbit_eval import fingerprint,episode
from .orbit_policy import ROOT
from .select_phase import save


def ramp_trial(row):
    from functools import partial
    from .grip_sense import Sense
    from .grip_train import run
    from .grip_load_train import road
    from .train_coord import ramp
    d=row['domain']
    r=run((d,row['start'],True,False),controller=lambda _:Sense(),schedule=partial(ramp,row),
          road=road(d),audit=True,stair_policy='arc' if os.environ.get('D1_TEST_ARC')=='1' else 'orbit')
    def select(data):
        return {k:data[k] for k in ('passed','state','active_steps','speed_rmse_mps','upward_Ns')}
    return dict(name=row['name'],group=row['group'],current=select(r),previous=select(row['current']))


def run(root,stage,n,arc=False):
    if arc:
        from .arc_eval import digest as snapshot
        os.environ['D1_TEST_ARC']='1'
    else:
        snapshot=fingerprint
    os.environ['D1_TEST_ORBIT']='1'
    (root/'pairs').mkdir(parents=True,exist_ok=True)
    frozen=snapshot()
    if stage=='native':
        suites.native_courses(root,n,'arc' if arc else True)
    elif stage=='circuit':
        jobs=[(k,s,'arc' if arc else 'orbit') for k in circuit.HOLDOUT for s in (.60,.70,.80)]
        with ProcessPoolExecutor(n) as pool:
            results=list(pool.map(circuit.trial,jobs))
        save(root/'circuit.json',results)
        print('circuit',sum(r['completed'] for r in results),len(results),flush=True)
    elif stage=='recheck':
        # The detector range changed after the locked-policy comparison.
        # Preserve the original files and verify the released driver separately.
        rows=[r for part in ('test','novel') for r in suites.read(ROOT/(part+'.json'))['rows']]
        jobs=[(g['scene'],'learned') for g in rows]
        checked=[]
        with ProcessPoolExecutor(n) as pool:
            for g,new in zip(rows,pool.map(episode,jobs),strict=True):
                old=g['runs']['learned']
                if (old['options'],old['state'],old['end'])!=(new['options'],new['state'],new['end']):
                    raise ValueError('Changed rollout '+new['name'])
                checked.append(new['name'])
                if len(checked)%12==0:
                    print('unchanged',len(checked),flush=True)
        save(root/'recheck.json',checked)
    elif stage=='ramps':
        from .sense_eval import read
        jobs=read('blind')+read('confirm')
        if len(jobs)!=384:
            raise ValueError('Missing paired ramp inputs')
        results=[]
        with ProcessPoolExecutor(n) as pool:
            for r in pool.map(ramp_trial,jobs):
                results.append(r)
                if len(results)%32==0:
                    print('ramps',len(results),sum(x['current']['passed'] for x in results),flush=True)
        save(root/'ramps.json',results)
    elif stage=='web':
        suites.web_courses(root,n,'Arc' if arc else 'Orbit')
    else:
        suites.navigation(root,stage.split('-')[1],n)
    if frozen!=snapshot():
        raise ValueError('Policy changed')
    save(root/(stage+'-version.json'),frozen)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=('native','web','nav-native','nav-wasm','circuit','ramps','recheck'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--arc',action='store_true')
    a=p.parse_args()
    run(a.root,a.stage,a.workers,a.arc)
