"""Post-hoc diagnostic: identical Orbit/Arc choices except the dual-wall side bid."""
from concurrent.futures import ProcessPoolExecutor
from .sail_eval import read,digest,matches,summary,ROOT,save
from .sail_trial import trial
from .sail_policy import Sail
from .sail_audit import sign_test


def replay(g):
    a=Sail()
    # Keep the learned direct actions, alignment and pace. Replace only the
    # bilateral value comparison with the pre-locked piecewise gap rule.
    a.variant='matched'
    assert a.arm=='arc'
    for arm,r in g['runs'].items():
        if arm!='arc' and matches(a,r):
            return dict(name=r['name'],source=arm)
    return dict(name=g['scene']['name'],run=trial(g['scene'],a))


if __name__=='__main__':
    rows=[]
    for split in ('blind','shift'):
        data=read(split)
        assert data['weights']==digest()
        rows+=data['rows']
    with ProcessPoolExecutor(5) as pool:
        control=list(pool.map(replay,rows))
    pairs=[]
    for g,m in zip(rows,control,strict=True):
        alt=g['runs'][m['source']] if 'source' in m else m['run']
        pairs.append(dict(runs=dict(sail=g['runs']['sail'],geometry=alt)))
    stats=summary(pairs)['geometry']
    null=sign_test(pairs,'geometry')
    delta=stats['wins']-stats['losses']
    p=sum(n for x,n in null.items() if abs(x)>=abs(delta))/sum(null.values())
    print(stats['passed'],stats['wins'],stats['losses'],stats['delta_ci'],p,sum('run' in r for r in control))
    save(ROOT/'side_control.json',dict(weights=digest(),stats=stats,p=p,control=control))
