"""Independent, locked multi-obstacle comparison with full-body scoring."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
import numpy as np
from . import prism_eval as previous
from .axis_eval import describe as paired
from .span_course import courses
from .span_trial import run
from .span_data import ROOT,save,read
from .span_stop import stopped,sustain

ARMS=('span','rule','prism','old_rule','no_air','late','no_path','no_second','no_stop',
      'no_energy','no_calf','initial','no_lead')
PRIMARY=ARMS[1:]
BRAKE=('span','prism')
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop')


def digest():
    base=ROOT.parent.parent
    previous.check()
    files=[base/('span_'+k+'.py') for k in ('course','data','trial','policy','value','fit','rules',
        'route','calibrate','stop','eval','review','diagnose')]
    files+=[ROOT/(k+'.json') for k in ('diagnosis','train','cal','calibration','net','tree','route',
                                         'selection','rule','actor')]
    files+=[ROOT/(k+'.npz') for k in ('train','cal')]
    files+=[base/'SPAN_PROTOCOL.md',base/'results/prism/lock.json']
    files+=[base/'results/prism'/(k+'.json') for k in previous.SETS]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()


@lru_cache(maxsize=None)
def actor(mode):
    if mode in ('prism','old_rule'):return None
    if mode=='rule':return read('rule')
    net=read('actor')
    if mode=='initial':net.update(read('selection')['span']['candidates'][0]['net'])
    return net


def simulate(scene,mode,trace=None):
    if mode not in ARMS:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='span' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['span']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['span']=item.pop('axis')
    return stats


def evaluate(job):
    scene,arm,split=job
    kept=[]
    def capture(s,a,first):
        if first:kept.extend((s,a))
    brake=split.endswith('brake') or split=='pair_stop'
    r=simulate(scene,arm,capture if brake else None)
    # Retain the two-second snapshot before appending four more seconds.
    before=deepcopy(r) if brake else r
    return before,sustain(*kept,r) if brake else None


def suite(split,pool):
    before=time.monotonic()
    check()
    original=None
    arms=ARMS
    brake=split.endswith('brake') or split=='pair_stop'
    if split in ('archive','old_brake','regression'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('span','prism') if split=='archive' else ('span',)
    else:
        if brake:arms=('span','prism','no_stop','rule') if split=='pair_stop' else BRAKE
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
            assert {k:v for k,v in row['runs']['prism'].items() if k!='plans'}==original[i]['runs']['prism'],s['name']
        rows.append(row)
        if i%8==7:print(split,i+1,round(time.monotonic()-before,1),flush=True)
    check()
    stats=describe(rows,brake)
    if brake:
        for m in arms:
            stats[m]['strictStop']=sum(stopped(r,m,split=='pair_stop') for r in rows)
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
            r=row['runs']['span']
            def ok(m):
                if row['holds']:return stopped(row,m,split=='pair_stop')
                return row['runs'][m]['fast']
            if not ok('span'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('span'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_SPAN_WORKERS','8'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():check()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in (*SETS,'probe','legacy_detection'))
                    save('lock',digest())
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
