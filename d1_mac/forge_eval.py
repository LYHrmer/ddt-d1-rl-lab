"""Independent, locked multi-obstacle comparison with full-body scoring."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
from . import echo_eval as previous
from .axis_eval import describe as paired
from .forge_course import courses
from .nova_trial import run
from .forge_data import ROOT,save,read
from .span_stop import stopped,sustain

from .cedar_audit import ContactClock
from .kite_meter import Meter

from .forge_policy import Forge
from .forge_power import deploy,options
from .forge_refine import actor as refined,candidates,SEEDS

PARENTS=('echo','nova','rule','direct','apex','timeout_exit')
ARMS=('forge',*PARENTS,'no_carry','no_memory','no_drive','no_forecast','flat_speed','old_readout',
      'no_motor','no_power','late_motor','no_timing','fixed_lead','mean','matched','first_stage','decoder',
      'seed0','seed1','seed2','wheel0','wheel1','wheel2')
PRIMARY=ARMS[1:]
BRAKE=ARMS
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop','old_pair_stop')


def digest():
    base=ROOT.parent.parent
    previous.check()
    files=[base/('forge_'+k+'.py') for k in ('course','data','policy','basis','audit','predict',
        'means','train','eval','dev','refine','power','impulse','authority','link','misses','review','risk')]
    keys=['basis','reconstruction','first','development','forecast','impulse','traction','identification','selection','final','averages','actor']
    keys+=[tag+str(seed) for tag in ('training_','refine_','power_') for seed in SEEDS]
    files+=[ROOT/(k+'.json') for k in keys]
    files+=[base/k for k in ('kite_meter.py','echo_eval.py','forge_policy.js','forge_io.js',
           'FORGE_PROTOCOL.md','cedar_audit.py','span_stop.py','axis_eval.py','nova_trial.py')]
    files+=[base/'results/echo'/(k+'.json') for k in (*previous.SETS,'lock','actor')]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()
    assert read('actor')==read('final')


@lru_cache(maxsize=None)
def actor(mode):
    net=read('actor')
    if mode=='first_stage':return read('first')
    if mode=='decoder':return refined(candidates()['decoder'])
    if mode.startswith('wheel'):return deploy(options()[str(SEEDS[int(mode[-1])])])
    if mode.startswith('seed'):return refined(candidates()[str(SEEDS[int(mode[-1])])])
    if mode in ('mean','matched','fixed_lead'):
        bank=read('averages')
        return dict(net,averages=bank,forge=dict(net['forge'],alt=bank))
    return net

def simulate(scene,mode,trace=None):
    if mode in PARENTS:return previous.simulate(scene,mode,trace)
    if mode not in ARMS:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True,Forge)

def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='forge' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['forge']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['forge']=item.pop('axis')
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
            if timing and arm=='forge':meters.append(Meter(s,a,actor('matched')['averages']))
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
        arms=('forge','echo') if split=='archive' else ('forge',)
    else:
        if brake:arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=min(4,len(arms))))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={},holds={},audit={})
        for m in arms:
            r,hold,audit=next(it)
            if audit:row['audit'][m]=audit
            row['runs'][m]=r
            if brake:row['holds'][m]=hold
        if split=='archive':
            assert row['runs']['echo']==original[i]['runs']['echo'],s['name']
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
            r=row['runs']['forge']
            def ok(m):
                if row['holds']:return stopped(row,m,split.endswith('pair_stop'))
                return row['runs'][m]['fast']
            if not ok('forge'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('forge'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_FORGE_WORKERS','8'))) as pool:
        for action in sys.argv[1:]:
            if action=='lock':
                if (ROOT/'lock.json').exists():check()
                else:
                    assert not any((ROOT/(s+'.json')).exists() for s in (*SETS,'probe'))
                    assert read('final')==deploy(options()[read('traction')['chosen']])
                    assert all(z['maxError']<1e-12 for z in read('reconstruction'))
                    assert len(read('identification')['train'])==512
                    save('actor',read('final'))
                    save('lock',digest())
                    check()
                print('locked',flush=True)
            elif action=='report':report()
            elif action in SETS:suite(action,pool)
            else:raise ValueError(action)
