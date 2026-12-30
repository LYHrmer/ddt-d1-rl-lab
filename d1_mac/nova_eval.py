"""Independent, locked multi-obstacle comparison with full-body scoring."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
from . import apex_eval as previous
from .axis_eval import describe as paired
from .nova_course import courses
from .nova_trial import run
from .nova_data import ROOT,save,read
from .span_stop import stopped,sustain

from .cedar_audit import ContactClock
from .kite_meter import Meter

from . import apex_exit_eval as exits
from .apex_authority import Student
from .nova_policy import SIZE

PARENTS=('apex','rule','direct','speed_only','timeout_exit','kite','vista')
ARMS=('nova',*PARENTS,'no_carry','old_exit','warm','no_motor','mean','sequence','matched')
PRIMARY=ARMS[1:]
BRAKE=ARMS
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop','old_pair_stop')


def digest():
    base=ROOT.parent.parent
    assert exits.digest()==previous.read('exit_lock')
    files=[base/('nova_'+k+'.py') for k in ('course','data','input','policy','trial','collect',
        'means','train','fit','eval')]
    files+=[ROOT/(k+'.json') for k in ('teacher','warm','fit','training','dev','selection','final','averages','actor')]
    files+=[base/'kite_meter.py',base/'apex_eval.py',base/'nova_policy.js',base/'nova_io.js',base/'apex_authority.py']
    files+=[base/'NOVA_PROTOCOL.md',base/'cedar_audit.py',base/'span_stop.py',base/'axis_eval.py']
    files+=[base/'results/apex'/(k+'.json') for k in (*previous.SETS,'exit_lock','surrogates')]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()
    assert read('actor')==read('final')


@lru_cache(maxsize=None)
def actor(mode):
    net=read('actor')
    if mode=='warm':return dict(read('warm'),theta=[0.]*SIZE)
    if mode=='no_motor':return dict(net,theta=net['theta'][:80]+[0.]*(SIZE-80))
    if mode in ('mean','sequence','matched'):return dict(net,averages=read('averages'))
    return net


def simulate(scene,mode,trace=None):
    if mode=='speed_only':
        return previous.run(scene,previous.actor('apex'),mode,trace,True,Student)
    if mode in PARENTS:return exits.simulate(scene,mode,trace)
    if mode not in ARMS:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='nova' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['nova']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['nova']=item.pop('axis')
    return stats


def evaluate(job):
    scene,arm,split=job
    brake=split.endswith('brake') or split.endswith('pair_stop')
    timing=split in ('test','stress') and arm in ARMS
    held=[];clocks=[];meters=[]
    def capture(s,a,first):
        if first:
            held.extend((s,a))
            if timing:clocks.append(ContactClock(s))
            if timing and arm=='nova':meters.append(Meter(s,a,actor('matched')['averages']))
    result=simulate(scene,arm,capture if brake or timing else None)
    if timing:
        audit=dict(flight=clocks[0].summary(result['actions']))
        if meters:audit['servo']=meters[0].summary()
        return result,None,audit
    if brake:
        snapshot=deepcopy(result)
        return snapshot,sustain(*held,result),None
    return result,None,None


def suite(split,pool):
    before=time.monotonic()
    check()
    if (ROOT/(split+'.json')).exists():raise RuntimeError('previously evaluated '+split)
    original=None
    arms=ARMS
    brake=split.endswith('brake') or split.endswith('pair_stop')
    if split in ('archive','old_brake','regression','old_pair_stop'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'old_pair_stop':('old_pair_stop','pair_stop'),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('nova','apex') if split=='archive' else ('nova',)
    else:
        if brake:arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=min(2,len(arms))))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={},holds={},audit={})
        for m in arms:
            r,hold,audit=next(it)
            if audit:row['audit'][m]=audit
            row['runs'][m]=r
            if brake:row['holds'][m]=hold
        if split=='archive':
            assert row['runs']['apex']==original[i]['runs']['apex'],s['name']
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
            r=row['runs']['nova']
            def ok(m):
                if row['holds']:return stopped(row,m,split.endswith('pair_stop'))
                return row['runs'][m]['fast']
            if not ok('nova'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('nova'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_NOVA_WORKERS','8'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():check()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in (*SETS,'probe'))
                    assert read('final')['base']==previous.previous.read('actor')
                    assert len(read('teacher'))==384
                    save('actor',read('final'))
                    save('lock',digest())
                    check()
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
