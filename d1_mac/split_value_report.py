"""Blind evaluation of each marginal prediction, separate from closed-loop driving."""
import argparse
import json
from pathlib import Path
import numpy as np
from .grip_split_value import HEADS,ROOT,model,signatures,predict,balanced_model,balanced_signatures
from .split_value_targets import GAP,read,effects,SEED
from .train_split_value import samples,fit,rebalance,replay_weights
from .select_phase import save


def describe(trials):
    x,y=samples(trials)
    d=dict(trajectories=len(trials),empty=sum(not t['rows'] for t in trials),decisions=len(x))
    for j,k in enumerate(HEADS):
        v=y[:,j]
        high=abs(v)>=GAP
        d[k]=dict(high=int(high.sum()),positive=int((v>=GAP).sum()),
                  negative=int((v<=-GAP).sum()),weight_fraction=float(4*high.sum()/(len(v)+3*high.sum())))
    return d


def compare_directions(y,z):
    pos=y>0
    chosen=z>0
    n=len(y)
    good=pos==chosen
    return dict(n=n,positive=int(pos.sum()),choose_alt=int(chosen.sum()),correct=int(good.sum()),
                majority=int(max(pos.sum(),n-pos.sum())),correct_pos=int((pos&good).sum()),
                correct_neg=int((~pos&good).sum()),
                balanced=float((good[pos].mean()+good[~pos].mean())/2) if pos.any() and not pos.all() else None)


def assess(test,heads):
    x,y=samples(test)
    result={}
    for j,h in enumerate(HEADS):
        z=np.array([predict(heads[h],obs) for obs in x])
        v=y[:,j]
        changed=abs(v)>1.e-8
        high=abs(v)>=GAP
        result[h]=dict(non_tied=compare_directions(v[changed],z[changed]),
                       high=compare_directions(v[high],z[high]),
                       mean_abs_error=float(np.mean(abs(z-np.tanh(v/GAP)))))
    return result


def main(work,confirmation=False):
    policy=model()
    groups={k:read(work,k) for k in ('archive','extra','near','validation','blind')}
    if confirmation:
        groups.update(counter=read(work,'counter'),confirmation=read(work,'confirmation'))
    domains=[json.dumps(t['case']['domain'],sort_keys=True) for g in groups.values() for t in g]
    if len(set(domains))!=len(domains):raise ValueError('Overlapping physical inputs')
    regular=groups['archive']+groups['extra']
    train=regular+groups['near']
    test=groups['confirmation' if confirmation else 'blind']
    if fit(train,True)!=policy['heads']:raise ValueError('Weights changed after training')
    if confirmation:
        balanced=balanced_model()['heads']
        if rebalance(work,policy['heads'],train)!=balanced:raise ValueError('Changed balanced head')
        drive_train=train+groups['counter']
        _,y=samples(drive_train)
        w=replay_weights(y[:,1],True,True)
        drive=describe(drive_train)['drive']
        drive['weight_fraction']=float(w[abs(y[:,1])>=GAP].sum()/w.sum())
        data=dict(weights=balanced_signatures(),initial=signatures(),
                  neighbours=[t['case'] for t in groups['counter']],
                  drive_cases=len(drive_train),drive_decisions=len(w),drive=drive,
                  counter=describe(groups['counter']),confirmation=describe(test),
                  split=assess(test,policy['heads']),balanced=assess(test,balanced))
        save(ROOT/'confirmation_directions.json',data)
        print(drive,data['balanced'])
        return
    compared={k:assess(test,h) for k,h in [('regular',fit(regular,False)),('near',fit(train,False)),
                                          ('priority',policy['heads'])]}
    summary={k:describe(t) for k,t in groups.items()}
    summary.update(regular=describe(regular),train=describe(train))
    # Retain the actual contrasts, including weak and conflicting labels.
    records=[]
    for split,trials in groups.items():
        for t in trials:
            points=[]
            for row in t['rows']:
                gain,interaction=effects(row)
                rec=[row['tick'],*gain.tolist(),*interaction.tolist()]
                if split=='blind':rec.extend(predict(policy['heads'][k],row['obs']) for k in HEADS)
                points.append(rec)
            records.append(dict(split=split,name=t['case']['name'],points=points))
    data=dict(weights=signatures(),threshold=GAP,neighbour_seed=SEED,summary=summary,
              blind=compared,neighbours=[r['case'] for r in groups['near']])
    save(ROOT/'directions.json',data)
    save(ROOT/'contrasts.json',dict(columns=['tick','pose','drive','pose_interaction','drive_interaction',
                                          'blind_only_pose_prediction','blind_only_drive_prediction'],rows=records))
    print(summary['train'],compared['priority'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--confirmation',action='store_true')
    args=p.parse_args()
    main(args.work,args.confirmation)
