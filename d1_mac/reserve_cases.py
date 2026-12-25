"""Archives and blind deceleration splits for the propulsion study."""
import json
from functools import partial
from pathlib import Path
from .grip_train import run
from .grip_load_train import road
from .train_coord import ramp, random_cases

ROOT=Path(__file__).parent/'results/stair_reserve'
SEED=421718

def archive():
    for batch in ('transfer','confirmation'):
        old=json.loads((ROOT.parent/'stair_joint'/(batch+'.json')).read_text())
        for r in old['rows']:
            yield dict(batch=batch,**{k:v for k,v in r.items() if k not in ('previous','current')},
                       previous=r['current'])

def fresh(seed=SEED,n=96):
    for moving in (False,True):
        for c in random_cases(seed+int(moving),n,moving):
            yield dict(batch='blind',**c)

def evaluate(c,policy):
    d=c['domain']
    a=policy()
    r=run((d,c['start'],True,False),controller=lambda _:a,schedule=partial(ramp,c),
          road=road(d),audit=True,stage_detail=True)
    return r
