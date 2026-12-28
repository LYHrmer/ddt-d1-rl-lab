"""Learn when to recover, redistribute or leave the wheel-only controller alone."""
from pathlib import Path
import argparse
import json
from .grip_axle import choose
from .fit_axle import fit
from .grip_phase import VERSION
from .phase_prediction import FIELDS
from .fit_phase import entries,options_from_training
from .phase_cases import ROOT
from .select_phase import score,save,stats


def select(work):
    cases=json.loads((work/'wheel.json').read_text())
    search=json.loads((work/'early.json').read_text())
    rank=json.loads((work/'rank.json').read_text())
    t=search[-1]['gate']
    options=options_from_training(work)
    ids=[a['option'] for a in sorted(rank,key=lambda a:-a['reward'])[:2]]
    data=[{int(k):v for k,v in json.loads((work/f'all-{j}.json').read_text()).items()} for j in ids]
    observations=entries(work,t)
    targets=[i for i,c in enumerate(cases) if c['default']['passed'] and not c['previous']['passed']]
    rewards=[]
    for i in observations:
        base=cases[i]['wheel']
        # Prioritise changes to completion on the 27 previous regressions,
        # without multiplying small changes in their speed or pitch.
        rewards.append([0.]+[(8 if i in targets and base['passed']!=r[i]['passed'] else 1)
                              *score(base,r[i]) for r in data])
    # Splits use sensor features at the *first* warning only. Penalise
    # complexity and false interventions on previously recovered cases.
    models=[]
    for depth in (0,1,2):
        utility,tree=fit(list(observations.values()),rewards,depth,min_leaf=25,penalty=40.,features=FIELDS)
        modes={i:choose(tree,x) for i,x in observations.items()}
        r={i:(data[m-1][i] if m else cases[i]['wheel']) for i,m in modes.items()}
        focus=[i for i in targets if i in modes]
        models.append(dict(tree=tree,utility=utility,selected=sum(v>0 for v in modes.values()),
                           targets=stats(focus,r,cases),**stats(observations,r,cases)))
    best=max(models,key=lambda m:m['utility'])
    policy=dict(version=VERSION,features=FIELDS,action=[options[j] for j in ids],gates=[t,t],tree=best['tree'])
    save(ROOT/'selection.json',dict(search=search,screen=rank,finalists=ids,models=models,completion_weight=8,
                                   candidates=[stats(observations,r,cases) for r in data]))
    save(ROOT/'policy.json',policy)
    print('locked',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    select(p.parse_args().work)
