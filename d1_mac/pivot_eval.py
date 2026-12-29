"""Independent, locked multi-obstacle comparison with full-body scoring."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib,os,sys,time
import numpy as np
from . import lever_eval as previous
from .axis_eval import describe as paired
from .pivot_course import courses
from .pivot_trial import run
from .pivot_data import ROOT,save,read
from .span_stop import stopped,sustain

ARMS=('pivot','rule','lever','old_rule','direct','constant','span','hold','initial','no_critic',
      'no_gate','no_memory','no_preview','no_recovery','no_load','no_trim','no_brake','prior_motor','offset_motor','other_critic')
PRIMARY=ARMS[1:]
BRAKE=('pivot','lever','rule','no_brake','fixed_ramp')
SETS=('test','stress','archive','regression','brake','old_brake','pair_stop','old_pair_stop')


def digest():
    base=ROOT.parent.parent
    previous.check()
    files=[base/('pivot_'+k+'.py') for k in ('course','data','trial','policy','value','pilot','halt',
        'brake','train','gate','reliable','eval','review','replay_before')]
    files+=[ROOT/(k+'.json') for k in ('before','pilot','halt','braking','stop_training','stopping','init',
        'train','base','match','crossfit','critic','calibration','intermediate','route','selection','rule','specialist','confirmation','alternate','actor')]
    files+=[base/'PIVOT_PROTOCOL.md',base/'results/lever/lock.json']
    files+=[base/'results/lever'/(k+'.json') for k in previous.SETS]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()


@lru_cache(maxsize=None)
def actor(mode):
    if mode in ('lever','direct','constant','span','old_rule'):
        return previous.actor('rule' if mode=='old_rule' else mode)
    if mode=='rule':return read('rule')
    if mode=='initial':return read('init')
    if mode=='other_critic':return read('alternate')
    net=read('actor')
    if mode in ('prior_motor','offset_motor'):
        from .pivot_value import unpack
        # Retain the learned intervention gate, recurrent dynamics, critic and
        # brake. Only switch the ten physical actuator readouts. Re-evaluate
        # in closed loop, so all future states are allowed to differ.
        w=np.array(net['w'])
        head=unpack(w)[2]
        prior=unpack(read('init')['w'])[2]
        start=int(mode=='offset_motor')
        head[1:,start:]=prior[1:,start:]
        net['w']=w.tolist()
    return net


def simulate(scene,mode,trace=None):
    if mode not in ARMS and mode not in BRAKE:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='pivot' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['pivot']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['pivot']=item.pop('axis')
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
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'old_pair_stop':('old_pair_stop','pair_stop'),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('pivot','lever') if split=='archive' else ('pivot',)
    else:
        if brake:arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=min(4,len(arms))))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={},holds={})
        for m in arms:
            r,hold=next(it)
            row['runs'][m]=r
            if brake:row['holds'][m]=hold
        if split=='archive':
            assert row['runs']['lever']==original[i]['runs']['lever'],s['name']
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
            r=row['runs']['pivot']
            def ok(m):
                if row['holds']:return stopped(row,m,split.endswith('pair_stop'))
                return row['runs'][m]['fast']
            if not ok('pivot'):
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row['holds'].get('pivot'),otherPassed=[k for k,v in row['runs'].items() if ok(k)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_PIVOT_WORKERS','8'))) as pool:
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
