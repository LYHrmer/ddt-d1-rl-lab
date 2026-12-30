"""Independent, locked multi-obstacle comparison with full-body scoring."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
from . import cedar_eval as previous
from .axis_eval import describe as paired
from .vista_course import courses
from .vista_trial import run
from .vista_data import ROOT,save,read
from .span_stop import stopped,sustain

from .cedar_audit import Actuation,ContactClock

ARMS=('vista','rule','prior_rule','old_rule','pivot','cedar','direct','constant',
      'no_space','no_reach','no_brake','no_timing','always_early','snapshot','short',
      'direct_q','no_motor','no_memory','first_reward','spatial','warm','no_cadence','tied')
PRIMARY=ARMS[1:]
BRAKE=('vista','rule','pivot','cedar','direct','no_space','no_reach','no_brake','spatial')
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop','old_pair_stop')


def digest():
    base=ROOT.parent.parent
    previous.check()
    files=[base/('vista_'+k+'.py') for k in ('course','data','trial','policy','train','fit',
        'motor','select','eval','review','continuous','ppo')]
    files+=[ROOT/(k+'.json') for k in ('pairs','motor_search','learned','fit','refit','calibrated','selection','rule','actor','spatial','warm','ppo','ppo_dev','continuous')]
    files+=[base/'VISTA_PROTOCOL.md',base/'results/cedar/lock.json',base/'cedar_audit.py',base/'cedar_train.py']
    files+=[base/'results/cedar'/(k+'.json') for k in previous.SETS]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()
    assert read('actor')==read('continuous')


@lru_cache(maxsize=None)
def actor(mode):
    if mode in ('pivot','lever','direct','constant','span','old_rule','prior_rule','cedar'):
        return previous.actor('rule' if mode=='prior_rule' else mode)
    if mode=='spatial':return read('spatial')
    if mode=='warm':return dict(read('spatial'),free=read('warm'))
    if mode=='first_reward':
        first=read('learned')
        net=deepcopy(read('actor'))
        net['heads']=first['heads']
        for key,head in net['heads'].items():
            head[-1]+=net['offsets'][0 if key.startswith('stop') else 1]
        return net
    return read('rule' if mode=='rule' else 'actor')


def simulate(scene,mode,trace=None):
    if mode not in ARMS and mode not in BRAKE:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='vista' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['vista']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['vista']=item.pop('axis')
    return stats


def evaluate(job):
    scene,arm,split=job
    brake=split.endswith('brake') or split.endswith('pair_stop')
    instrument=arm=='vista' and split in ('test','stress')
    timing=split in ('test','stress') and arm in ('vista','no_timing')
    held=[];meter=[];clocks=[]
    def capture(s,a,first):
        if first:
            held.extend((s,a))
            if timing:clocks.append(ContactClock(s))
            if instrument:meter.append(Actuation(s,a,'cedar'))
    result=simulate(scene,arm,capture if brake or instrument or timing else None)
    air=clocks[0].summary(result['actions']) if timing else None
    if instrument:
        audit=meter[0].summary(held[1].effects)
        assert audit['flips']==result['usage']['flips']
        if timing:audit['flight']=air
        return result,None,audit
    if timing:return result,None,dict(flight=air)
    if brake:
        snapshot=deepcopy(result)
        return snapshot,sustain(*held,result),None
    return result,None,None


def suite(split,pool):
    before=time.monotonic()
    check()
    original=None
    arms=ARMS
    brake=split.endswith('brake') or split.endswith('pair_stop')
    if split in ('archive','old_brake','regression','old_pair_stop'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'old_pair_stop':('old_pair_stop','pair_stop'),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('vista','cedar') if split=='archive' else ('vista',)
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
            assert row['runs']['cedar']==original[i]['runs']['cedar'],s['name']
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
            r=row['runs']['vista']
            def ok(m):
                if row['holds']:return stopped(row,m,split.endswith('pair_stop'))
                return row['runs'][m]['fast']
            if not ok('vista'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('vista'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_VISTA_WORKERS','8'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():check()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in (*SETS,'probe'))
                    # The continuous policy is the predeclared primary arm.
                    assert read('continuous')['epoch'] in (8,16,24)
                    save('actor',read('continuous'))
                    save('lock',digest())
                    check()
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
