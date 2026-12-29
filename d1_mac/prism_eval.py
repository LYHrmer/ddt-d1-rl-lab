"""Sealed, paired route evaluation, with historical reproduction and stop holds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib,os,sys,time
from . import vault_eval as previous
from .axis_eval import describe as paired
from .prism_course import courses
from .prism_trial import run
from .prism_data import ROOT,save,read

ARMS=('prism','rule','vault','legacy_rule','constant','no_edges','no_refresh','no_tail',
      'no_calf','no_landing','no_energy','initial')
PRIMARY=ARMS[1:]
BRAKE=('prism','vault')
SETS=('test','stress','archive','regression','brake','old_brake')


def digest():
    base=ROOT.parent.parent
    assert previous.digest()==previous.read('lock')
    files=[base/('prism_'+k+'.py') for k in ('course','data','returns','trial','policy','value','fit',
                                             'route','shadow','eval','review')]
    files+=[ROOT/(k+'.json') for k in ('pilots','train','rules','net','short','route','selection','rule','actor',
                                        'reference','observer')]
    files+=[base/'PRISM_PROTOCOL.md',base/'results/vault/lock.json']
    files+=[base/'results/vault'/(k+'.json') for k in previous.SETS]
    return dict(sha={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                arms=list(ARMS),primary=list(PRIMARY),brake=list(BRAKE))


def check():
    assert read('lock')==digest()


@lru_cache(maxsize=None)
def actor(mode):
    if mode in ('vault','legacy_rule'):return None
    if mode in ('rule','constant'):return read('rule')
    net=read('actor')
    if mode=='no_edges':net.update(read('short'))
    if mode=='initial':net.update(read('selection')['prism']['candidates'][0]['net'])
    return net


def simulate(scene,mode,trace=None):
    if mode not in ARMS:raise ValueError(mode)
    return run(scene,actor(mode),mode,trace,True)


def describe(rows,brake=False):
    mapped=[dict(runs={('axis' if k=='prism' else k):v for k,v in row['runs'].items()}) for row in rows]
    stats=paired(mapped,brake)
    stats['prism']=stats.pop('axis')
    for value in stats.values():
        for item in [value['rate'],*value['common'].values()]:item['prism']=item.pop('axis')
    return stats


def evaluate(job):
    scene,arm,split=job
    kept=[]
    def capture(s,a,first):
        if first:kept.extend((s,a))
    braking=split.endswith('brake') and arm=='prism'
    r=simulate(scene,arm,capture if braking else None)
    return r,dict(hold=previous.extend(*kept,r)) if braking else {}


def suite(split,pool):
    before=time.monotonic()
    check()
    original=None
    arms=ARMS
    if split in ('archive','old_brake','regression'):
        keys={'archive':('test','stress'),'old_brake':('old_brake','brake'),'regression':('archive','regression')}
        original=[r for key in keys[split] for r in previous.read(key)['rows']]
        scenes=[r['scene'] for r in original]
        arms=('prism',) if split=='regression' else ('prism','vault')
    else:
        if split=='brake':arms=BRAKE
        scenes=list(courses(split))
    rows=[]
    jobs=[(s,m,split) for s in scenes for m in arms]
    it=iter(pool.map(evaluate,jobs,chunksize=len(arms)))
    for i,s in enumerate(scenes):
        row=dict(scene=s,runs={})
        for m in arms:
            r,aux=next(it)
            row['runs'][m]=r
            row.update(aux)
        if original and split!='regression':
            assert {k:v for k,v in row['runs']['vault'].items() if k!='bodyMin'}==original[i]['runs']['vault'],s['name']
        rows.append(row)
        if i%8==7:print(split,i+1,round(time.monotonic()-before,1),flush=True)
    check()
    stats=describe(rows,split.endswith('brake'))
    save(split,dict(lock=read('lock'),rows=rows,stats=stats))
    print(split,[(k,v['success']) for k,v in stats.items()],flush=True)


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
            r=row['runs']['prism']
            def ok(g):
                return bool(g['brake'] and g['brake']['safe']) if split.endswith('brake') else g['fast']
            if not ok(r) or 'hold' in row and not row['hold']['held']:
                failures.append(dict(dataset=split,name=row['scene']['name'],state=r['state'],contacts=r['contacts'],
                    reason=r['reason'],brake=r['brake'],hold=row.get('hold'),otherPassed=[k for k,v in row['runs'].items() if ok(v)]))
    save('failures',failures)
    print('combined',[(a,s['success'],s['wins'],s['losses'],s.get('holm')) for a,s in stats.items()])


def beat(row):
    m=row['scene'].get('motions')
    return bool(m and all(u[-1]=='beat' for u in m))


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_PRISM_WORKERS','8'))) as pool:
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
