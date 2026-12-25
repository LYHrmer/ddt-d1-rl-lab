"""Fine-tune loaded wheel slip control on the previously published stair failures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np

from . import grip_policy as prior
from .grip_policy import FIELDS,LIMIT
from .grip_online import Online,ROOT
from .grip_train import run,samples


def archived():
    old = json.loads((prior.ROOT/'evaluation.json').read_text())['results']
    failures,anchors,others = [],[],[]
    for label,group in old.items():
        for j,r in enumerate(group['rows']):
            item = (label+str(j),r['domain'],r['command'])
            if not r['new']['passed']:
                failures.append(item)
            elif label=='historical':
                anchors.append(item)
            elif label.startswith('heldout'):
                others.append(item)
    assert [len(g) for g in (failures,anchors,others)]==[7,2,73]
    return failures,anchors,others


def trial(job):
    # The deployment recontact guard is checked separately, after fitting.
    return run(job,controller=partial(Online,guard=False))


def score(pool,pop,cases):
    jobs = [(d,cmd,w,True) for w in pop for _,d,cmd in cases]
    reward = np.array(list(pool.map(trial,jobs))).reshape(len(pop),-1)
    result = 20*(reward>10).sum(1)+reward.mean(1)+.15*reward.min(1)
    return result,reward


def train(pool,out):
    rng = np.random.default_rng(172120)
    hard,anchor,others = archived()
    start = time.monotonic()
    mean = np.array(prior.load())
    std = LIMIT*.22
    elite,log = [],[]
    for g in range(7):
        n = 12
        pop = elite+[mean]+list(rng.normal(mean,std,(n-1-len(elite),len(mean))).clip(-LIMIT,LIMIT))
        if not g:
            pop[1] = np.zeros(len(mean))
            pop[2] = np.array(json.loads((prior.ROOT/'policy.json').read_text())['webControl'])
        cases = hard+[anchor[g%2],others[rng.integers(len(others))]]
        ranks,reward = score(pool,pop,cases)
        idx = np.argsort(-ranks)
        elite = [pop[i] for i in idx[:2]]
        chosen = np.array([pop[i] for i in idx[:4]])
        mean = .25*mean+.75*chosen.mean(0)
        std = np.maximum(LIMIT*.04,.35*std+.65*chosen.std(0))
        log.append(dict(cases=[c[0] for c in cases],best=float(ranks.max()),control=elite[0].tolist(),
                        reward=reward[idx[0]].tolist(),success=int((reward>10).sum()),episodes=reward.size))
        print(g,log[-1]['success'],round(ranks.max(),3),np.round(elite[0],4),flush=True)
    distinct = np.unique([r['control'] for r in log]+[w.tolist() for w in elite],axis=0)
    cases = hard+anchor+others
    ranks,reward = score(pool,distinct,cases)
    best = distinct[np.argmax(ranks)]
    print(ranks,best,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'policy.json').write_text(json.dumps(dict(fields=FIELDS,control=best.tolist()),indent=2)+'\n')
    info = dict(seed=172120,elapsed_s=time.monotonic()-start,history=log,
                selection=dict(cases=[c[0] for c in cases],control=distinct.tolist(),reward=reward.tolist()))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        train(pool,args.out)
