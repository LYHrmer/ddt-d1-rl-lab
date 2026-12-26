"""Conservative policy improvement on training leaves with unresolved failures."""
import argparse
from pathlib import Path
import json
from .fit_axle import fit
from .fit_margin import response
from .grip_margin import FEATURES,choose
from .test_margin import ROOT,report,write,save,name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    work=p.parse_args().work
    policy=json.loads((ROOT/'policy.json').read_text())
    guard=json.loads((ROOT/'guard.json').read_text())
    parent=max(guard['models'],key=lambda r:r['score'])['tree']
    samples=guard['records']
    x=[r['entry'] for r in samples]
    cases=json.loads((work/'archive-previous.json').read_text())
    prior=[]
    for batch in ('archive','blind'):
        prior+=json.loads((ROOT.parent/'stair_traction'/(batch+'.json')).read_text())['rows']
    arms=[json.loads((work/f'finalist{i}.json').read_text())['rows'] for i in range(3)]
    y=[[c['previous']]+[r[i]['metrics'] for r in arms] for i,c in enumerate(cases)]
    rewards=[]
    for i,runs in enumerate(y):
        assert name(cases[i])==samples[i]['case']
        weight=3. if cases[i]['batch']=='blind' else (2. if prior[i]['previous']['passed'] else 1.)
        rewards.append([response(runs[0],r,weight)+
                        (15.*((r['active_steps']==4)-(runs[0]['active_steps']==4))
                         if runs[0]['passed'] and r['passed'] else 0.) for r in runs])

    def expand(tree,ids):
        if 'mode' not in tree:
            left=[i for i in ids if x[i][tree['feature']]<=tree['cut']]
            right=[i for i in ids if x[i][tree['feature']]>tree['cut']]
            return dict(tree,left=expand(tree['left'],left),right=expand(tree['right'],right))
        old=tree['mode']
        if not any(not y[i][old]['passed'] for i in ids):return tree
        gain,next_tree=fit([x[i] for i in ids],[rewards[i] for i in ids],2,
                           min_leaf=12,penalty=46.,features=FEATURES)
        if gain<=sum(rewards[i][old] for i in ids):return tree
        before=[y[i][old] for i in ids]
        after=[y[i][choose(next_tree,x[i])] for i in ids]
        # Admit a local split only if successes are preserved as a set and no
        # full-lift count is lost in that leaf of the training distribution.
        if any(b['passed'] and not a['passed'] for b,a in zip(before,after)):return tree
        def full(rows):return sum(r['passed'] and r['active_steps']==4 for r in rows)
        if full(after)<full(before):return tree
        return next_tree

    tree=expand(parent,[i for i,v in enumerate(x) if v is not None])
    rows=[]
    for i,c in enumerate(cases):
        mode=choose(tree,x[i]) if x[i] is not None else 0
        rows.append(dict(c,current=y[i][mode],mode=mode))
        samples[i].update(mode=mode,refit=rewards[i])
    guard['refined']=report(rows)
    policy['tree']=tree
    print(guard['refined']['fixed'],guard['refined']['lost'])
    print(guard['refined']['current']['active4'],guard['refined']['current']['speed_rmse_mps'])
    write('policy.json',policy)
    write('guard.json',guard)
    save('archive',rows)

if __name__=='__main__':main()
