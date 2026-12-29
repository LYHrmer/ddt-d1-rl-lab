"""Independent, locked multi-obstacle comparison with full-body scoring."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
import numpy as np
from . import span_eval as previous
from .axis_eval import describe as paired
from .lever_course import courses
from .lever_trial import run
from .lever_data import ROOT,save,read
from .span_stop import stopped,sustain

ARMS=('lever','rule','span','old_rule','constant','direct','template','initial','no_recovery',
      'no_next','no_rear','no_calf','no_energy','no_stop','no_success','no_miss','no_future_gap')
PRIMARY=ARMS[1:]
BRAKE=('lever','span','no_stop','rule')
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop','old_pair_stop')


def digest():
    base=ROOT.parent.parent
    previous.check()
    files=[base/('lever_'+k+'.py') for k in ('course','data','trial','policy','value','fit','rules',
        'route','sweep','timing','eval','review','diagnostics')]
    files+=[ROOT/(k+'.json') for k in ('before','pilot','timing','train','halt','cal','calibration','paired',
                    'direct','tree','route','selection','rule','actor')]
    files+=[base/'results/span/diagnostics.json']
    files+=[base/'LEVER_PROTOCOL.md',base/'results/span/lock.json']
    files+=[base/'results/span'/(k+'.json') for k in previous.SETS]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()


@lru_cache(maxsize=None)
def actor(mode):
    if mode in ('span','old_rule'):return previous.actor('rule' if mode=='old_rule' else mode)
    if mode in ('rule','constant'):return read('rule')
    net=read('actor')
    if mode=='direct':net.update(read('direct'))
    if mode=='initial':net.update(read('selection')['lever']['candidates'][0]['net'])
    return net


def simulate(scene,mode,trace=None):
    if mode not in ARMS:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='lever' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['lever']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['lever']=item.pop('axis')
    return stats


def evaluate(job):
    scene,arm,split=job
    kept=[]
    def capture(s,a,first):
        if first:kept.extend((s,a))
    brake=split.endswith('brake') or split.endswith('pair_stop')
    r=simulate(scene,arm,capture if brake else None)
    # Retain the two-second snapshot before appending four more seconds.
    before=deepcopy(r) if brake else r
    return before,sustain(*kept,r) if brake else None


def suite(split,pool):
    before=time.monotonic()
    check()
    original=None
    arms=ARMS
    brake=split.endswith('brake') or split.endswith('pair_stop')
    if split in ('archive','old_brake','regression','old_pair_stop'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'old_pair_stop':('pair_stop',),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('lever','span') if split=='archive' else ('lever',)
    else:
        if brake:arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=len(arms)))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={},holds={})
        for m in arms:
            r,hold=next(it)
            row['runs'][m]=r
            if brake:row['holds'][m]=hold
        if split=='archive':
            assert row['runs']['span']==original[i]['runs']['span'],s['name']
        rows.append(row)
        if i%8==7:print(split,i+1,round(time.monotonic()-before,1),flush=True)
    check()
    stats=describe(rows,brake)
    if brake:
        for m in arms:
            stats[m]['strictStop']=sum(stopped(r,m,split.endswith('pair_stop')) for r in rows)
    save(split,dict(lock=read('lock'),rows=rows,stats=stats))
    print(split,[(k,v.get('strictStop',v['success'])) for k,v in stats.items()],flush=True)

def report():
    check()
    sets={k:read(k) for k in SETS}
    assert all(o['lock']==read('lock') for o in sets.values())
    rows=sets['test']['rows']+sets['stress']['rows']
    stats=describe(rows)
    p=0.
    for j,k in enumerate(sorted(PRIMARY,key=lambda k:stats[k]['p'])):
        p=max(p,min(1.,(len(PRIMARY)-j)*stats[k]['p']))
        stats[k]['holm']=p
    groups={k:describe([r for r in rows if r['scene']['group']==k]) for k in ('single','triple','chain','rough')}
    groups['beat']=describe([r for r in rows if beat(r)])
    save('summary',dict(all=stats,groups=groups,**{k:o['stats'] for k,o in sets.items()}))
    failures=[]
    for split,study in sets.items():
        for row in study['rows']:
            r=row['runs']['lever']
            def ok(m):
                if row['holds']:return stopped(row,m,split.endswith('pair_stop'))
                return row['runs'][m]['fast']
            if not ok('lever'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('lever'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_LEVER_WORKERS','8'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():check()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in (*SETS,'probe'))
                    save('lock',digest())
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
