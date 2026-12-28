"""Check development cases separately from the untouched test seed pair."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from .phase_cases import ROOT as PHASE
from .select_phase import save
from .test_feedback import ROOT,evaluate,signatures,summary
from .train_feedback import BATCH,SURFACE


def cases():
    for f in ('archive','blind'):
        for c in json.loads((PHASE/(f+'.json')).read_text())['rows']:
            if f=='blind':group='prior_validation'
            elif c['previous']['passed'] and not c['current']['passed']:group='regressions'
            elif not c['previous']['passed'] and c['default']['passed']:group='prior_losses'
            else:continue
            label=BATCH[c['batch']]+SURFACE[c['group']]+str(c['index'])
            yield dict(**{k:c[k] for k in ('batch','group','index','domain','start','end','duration_s','onset_s')},
                       label=label,subset=group,previous=c['current'],previous_ticks=c['interventions'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    a=cli.parse_args()
    source=list(cases())
    hashes=signatures(True)
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(evaluate,source):
            rows.append(item)
            if len(rows)%100==0:print('history',len(rows),flush=True)
    assert hashes==signatures(True)
    groups={g:summary([r for r in rows if r['subset']==g]) for g in dict.fromkeys(r['subset'] for r in rows)}
    save(ROOT/'history.json',dict(reference='b0ebefa',weights=hashes,groups=groups,rows=rows))
    for k,r in groups.items():
        print(k,r['n'],[(r[v]['passed'],r[v]['active4']) for v in ('previous','current')])
