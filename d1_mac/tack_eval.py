"""Frozen matched rollouts. No contact is fed back to any controller."""
import json,sys,time,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .reef_flex_eval import read as archive,digest as prior,Flex
from .sail_trial import trial
from .sail_eval import summary as previous
from .select_phase import save
from .tack_policy import Tack,ROOT,ACTIONS,option,update
from .tack_data import generate

OLD={'history':['history'],'legacy':['legacy'],'regress':['regress'],'last':['blind','shift']}
ARMS=('tack','reef','rule','matched','fixed','crawl','safe','coast','stale','open')


def digest():
    files=[ROOT/(k+'.jsonl') for k in ('train','dev','extra_train','extra_dev')]+[ROOT/'policy.json']
    files+=[ROOT.parent.parent/(k+'.py') for k in ('tack_policy','tack_fit','tack_more','tack_data','tack_eval')]
    return dict(previous=prior(),current={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def read(part):
    return json.loads((ROOT/(part+'.json')).read_text())


def actor(arm):
    return Flex(variant='reef') if arm=='reef' else Tack(arm)


def matches(arm,r,src):
    if 'reef' in (arm,src):
        return False
    a=actor(arm)
    if not all(a.align(e['state'])==e['align'] for e in r['approaches']):
        return False
    for e in r['events']:
        a.sweep=e['sweep']
        a.pre=e['pre']
        if a.choose(e['obs'])!=e['a'] or a.joint!=e['joint']:
            return False
        if not a.joint:
            if 'tail' in e and a.pace(e['tail'])!=e['return']:
                return False
            continue
        if (arm=='coast')!=(src=='coast'):
            return False
        if 'k' not in e:
            continue
        side=e['a']-3
        pre=e['pre']
        obs=e['obs']
        mid=pre if arm in ('stale','open') else e['mid']
        tail,x,y=update(pre,mid,side)
        rear=max(obs[1]/2,tail+.16 if tail else 0)
        # Reuse even telemetry only when the value inputs are identical.
        if [rear,x,y]!=e['z'][:3] or option(e['z'],arm,obs,pre,side)!=e['k']:
            return False
    return True


def integrate(scene,arm):
    hits=[]
    def trace(s,initial):
        if not initial:
            return
        check=s.sensors.check_contacts
        def record(p):
            check(p)
            if s.sensors.collision and not hits:
                for ids in p.d.contact.geom:
                    for obstacle,link in (ids,ids[::-1]):
                        if obstacle in s.sensors.barriers:
                            j=int(p.m.geom(obstacle).name.split('_')[-1])
                            hits.append(dict(index=j,kind=s.world.boxes[j]['kind'],
                                             link=p.m.body(p.m.geom_bodyid[link]).name))
        s.sensors.check_contacts=record
    run=trial(scene,actor(arm),trace)
    assert bool(hits)==(run['state']=='collision')
    return run,hits


def paired(job):
    scene,old=job
    runs,contacts,reused={},{},{}
    for arm in ARMS:
        if arm=='reef' and old:
            runs[arm],contacts[arm]=old
            break
        for src,r in runs.items():
            if matches(arm,r,src):
                runs[arm]=r
                contacts[arm]=contacts[src]
                reused[arm]=src
                break
        if arm not in runs:
            runs[arm],contacts[arm]=integrate(scene,arm)
    return dict(scene=scene,runs=runs,contacts=contacts,reused=reused)


def jobs(part):
    if part in OLD:
        for key in OLD[part]:
            d=archive(key)
            assert d['weights']==prior()
            for g in d['rows']:
                yield g['scene'],(g['runs']['reef'],g['contacts']['reef'])
    else:
        if part not in ('dev','blind','shift'):
            raise ValueError(part)
        for scene in generate(part):
            yield scene,None


def summary(rows,paired=True):
    groups=[dict(runs={('sail' if k=='tack' else k):r for k,r in g['runs'].items()}) for g in rows]
    values=previous(groups,paired)
    values['tack']=values.pop('sail')
    for k,m in values.items():
        for key in ('joules','t'):
            if key in m:
                m[key]['tack']=m[key].pop('sail')
        first=[g['contacts'][k][0] for g in rows if g['contacts'][k]]
        m.update(links=Counter(h['link'] for h in first),objects=Counter(h['kind'] for h in first))
    return values


def run(part):
    seal=digest()
    if part=='lock':
        assert not any((ROOT/(k+'.json')).exists() for k in ('blind','shift','lock'))
        assert seal['previous']==archive('lock')
        save(ROOT/'lock.json',seal)
        return
    assert seal==read('lock')
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(8) as pool:
        for i,g in enumerate(pool.map(paired,jobs(part)),1):
            rows.append(g)
            if not i%16:
                print(part,i,round(time.monotonic()-start,1),flush=True)
    totals=summary(rows,part!='history')
    assert seal==digest()
    save(ROOT/(part+'.json'),dict(weights=seal,summary=totals,rows=rows))
    for name,v in totals.items():
        print(part,name,v['states'],v['links'],flush=True)
    if part=='shift':
        first=read('blind')
        assert first['weights']==seal
        save(ROOT/'combined.json',summary(first['rows']+rows))


if __name__=='__main__':
    for stage in sys.argv[1:]:
        run(stage)
