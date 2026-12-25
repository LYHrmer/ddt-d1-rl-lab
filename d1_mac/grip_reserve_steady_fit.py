"""Select a contact-based intervention using only paired development returns."""
import argparse
import json
from pathlib import Path
import numpy as np

from .grip_reserve_steady import ROOT,VERSION,choose
from .grip_reserve_steady_train import archive,SEED
from .grip_reserve_steady_select import score


def fit(rows,cases):
    x=np.array([r['features'] for r in rows])
    current=[r['candidate'] for r in rows]
    previous=[cases[r['row']]['current'] for r in rows]
    gain=np.asarray([score(a)-score(b) for a,b in zip(current,previous,strict=True)])
    fixed=np.array([a['passed'] and not b['passed'] for a,b in zip(current,previous,strict=True)])
    reject=np.array([not a['passed'] and b['passed'] for a,b in zip(current,previous,strict=True)])
    # Keep only contact and motion feedback, omitting raw axle and forward speeds.
    # Penalise unnecessary changes and give full four-riser success extra weight.
    for i,(a,b) in enumerate(zip(current,previous,strict=True)):
        gain[i]+=3*((a['active_steps']==4)-(b['active_steps']==4))
        gain[i]-=160*(a['speed_rmse_mps']-b['speed_rmse_mps'])+.5
    gain[fixed]=0.
    # Consider simple physical tests at the first visible edge. Each candidate
    # conjunction needs enough support and must preserve every archived pass.
    predicates=[]
    for j in [0,1,2,3,4,5,6,7,8,11,12,14,15]:
        for t in np.unique(np.quantile(x[:,j],np.arange(.05,1.,.05))):
            predicates.extend([(j,float(t),True),(j,float(t),False)])
    bits=np.asarray([(x[:,j]<=t)==lower for j,t,lower in predicates])
    denied=bits[:,reject].astype(np.int16)
    left,right=np.where(np.triu(denied@denied.T==0))
    tests=bits[left]&bits[right]
    sizes=tests.sum(1)
    keep=sizes>=8
    tests=tests[keep]
    left,right=left[keep],right[keep]
    if not len(left):
        raise ValueError('No supported steady selection')
    rules=[]
    covered=np.zeros(len(rows),bool)
    for _ in range(int(fixed.sum())):
        new=tests&~covered
        value=np.einsum('ij,j->i',new,gain)
        wins=new[:,fixed].sum(1)
        value+=wins*1000
        value[wins==0]=-np.inf
        best=value.argmax()
        if value[best]<5:break
        covered|=tests[best]
        rules.append([list(predicates[k]) for k in sorted({left[best],right[best]})])
        if np.all(covered[fixed]):break
    if covered[reject].any() or not np.all(covered[fixed]):
        raise ValueError('Intervention failed the replay guard')
    assert np.array_equal(covered,np.asarray([choose(rules,row) for row in x]))
    return dict(rules=rules,enabled=int(covered.sum()),prevented=int(reject.sum()),repairs=int(fixed.sum()))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('cache',type=Path)
    args.add_argument('--out',type=Path,default=ROOT)
    a=args.parse_args()
    cases=archive()
    def read(name):
        return json.loads((a.cache/(name+'.json')).read_text())
    rows=read('candidates')
    selection=fit(rows,cases)
    screen=read('screen')
    epochs=read('epochs')
    model=dict(version=VERSION,action=screen[-1][0]['w'],**selection)
    training=dict(seed=SEED,epochs=epochs,screen=screen,rows=rows)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'training.json').write_text(json.dumps(training,separators=(',',':'),allow_nan=False)+'\n')
    (a.out/'policy.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    print(selection)


if __name__=='__main__':
    main()
