"""Evaluate the all-eight development finalist without changing the locked policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from .effect_cases import ROOT,HARD,GUARDS,save,audit
from .grip_effect import Effect,signatures
from .test_settle import summary
from .phase_diagnostics import compare


def run(c,w):
    m,e=audit(c,Effect,effect_weights=w)
    return dict(c,current=m,after=e)


def replay(directory):
    """Show the extra rescue alongside the previous release, labelled as unselected."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .effect_replay import load,observe,record,Settle,build
    data=json.loads((ROOT/'alternative.json').read_text())
    assert data['weights']==signatures()
    class Candidate(Effect):
        def __init__(self):
            super().__init__(effect_weights=data['action'])
    examples={r['name']:r for r in data['focus']['rows']}
    cases=[dict(c,index=c['name'],command=c['start'],current=examples[c['name']]['alternative'],
                after=examples[c['name']]['events']) for c in load('focus')
           if c['name'] in HARD and not c['current']['passed']]
    out=Path(directory)
    out.mkdir(exist_ok=True,parents=True)
    target=out/'D1-Alternative.html'
    with TemporaryDirectory() as temp:
        files=[Path(temp)/s for s in ('old.json','new.json')]
        files[0].write_text(''.join(record(c,'previous',Settle) for c in cases))
        files[1].write_text(''.join(record(c,'current',Candidate,observe) for c in cases))
        build(None,files,target,baseline='6aef55b')
    page=target.read_text().replace('本轮策略','备选策略').replace('本轮','候选')
    page=page.replace('恢复效果评估与动作调整','未入选 · 介入时机试验')
    target.write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--replay',help='Only render the already evaluated, unselected candidate')
    args=p.parse_args()
    if args.replay:
        replay(args.replay)
        raise SystemExit
    d=json.loads((ROOT/'refinement.json').read_text())
    winner=max((c for c in d['candidates'] if c.get('stats',{}).get('n')==d['selected']['n']
                and c['stats']['fixed']==len(HARD)),key=lambda c:c['stats']['score'])
    w=winner['action']
    assert w!=d['action']
    out=dict(weights=signatures(),action=w,development=winner['stats'])
    with ProcessPoolExecutor(args.workers) as pool:
        for k in ('focus','blind'):
            current=json.loads((ROOT/(k+'.json')).read_text())
            assert current['weights']==out['weights']
            rows=list(pool.map(partial(run,w=w),current['rows']))
            if k=='focus':
                assert [r['name'] for r in rows]==HARD+GUARDS
                assert all(r['current']['passed'] for r in rows)
            paired=[dict(r,previous=o['current'],before=o['after']) for o,r in zip(current['rows'],rows,strict=True)]
            out[k]=dict(summary=summary(rows),vs_locked=summary(paired),ci=compare(paired,'previous'),
                        rows=[dict(name=r['name'],alternative=r['current'],events=r['after']) for r in rows])
            print(k,out[k]['summary']['current']['passed'],flush=True)
    assert out['weights']==signatures()
    save(ROOT/'alternative.json',out)
