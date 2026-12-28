"""Locked second stage. No new splits or test-dependent selection."""
import hashlib,json,sys,time
from concurrent.futures import ProcessPoolExecutor
from .reef_flex import Flex,ROOT,BASE,PROFILES,TIGHT
from .reef_eval import read as base,digest as first,save,summary
from .sail_trial import trial


def digest():
    files=[ROOT/(k+'.jsonl') for k in ('train','dev')]+[ROOT/'policy.json']
    files+=[ROOT.parent.parent/(k+'.py') for k in ('reef_flex','reef_flex_data','reef_flex_fit','reef_flex_eval')]
    return dict(base=first(),flex={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def read(stage):
    return json.loads((ROOT/(stage+'.json')).read_text())


def actor(arm):
    from .reef_eval import actor as parent
    if arm in ('sail','base'):
        return parent('sail' if arm=='sail' else 'reef')
    return Flex(variant=arm)


def matches(arm,r):
    a=actor(arm)
    if not all(a.align(e['state'])==e['align'] for e in r['approaches']):
        return False
    for e in r['events']:
        a.sweep=e['sweep']
        a.wall=e['wall']
        if a.choose(e['obs'])!=e['a'] or a.config!=e['profile']:
            return False
        if a.config is None:
            if 'tail' in e and a.pace(e['tail'])!=e['return']:
                return False
        elif e.get('amplitude',PROFILES[a.config][0])!=(TIGHT if a.tight else PROFILES[a.config][0]):
            return False
    return True


def integrate(scene,arm):
    contacts=[]
    def trace(s,initial):
        if not initial:
            return
        original=s.sensors.check_contacts
        def watch(p):
            original(p)
            if s.sensors.collision and not contacts:
                for ids in p.d.contact.geom:
                    for obstacle,link in (ids,ids[::-1]):
                        if obstacle in s.sensors.barriers:
                            i=int(p.m.geom(obstacle).name.split('_')[-1])
                            contacts.append(dict(index=i,kind=s.world.boxes[i]['kind'],
                                                 link=p.m.body(p.m.geom_bodyid[link]).name))
        s.sensors.check_contacts=watch
    r=trial(scene,actor(arm),trace)
    return r,contacts


def paired(g):
    runs={'base':g['runs']['reef'],'sail':g['runs']['sail']}
    hits={'base':g['contacts']['reef'],'sail':([] if g['runs']['sail']['passed'] else g['contacts']['sail'])}
    reuse={}
    for arm in (('reef','rule','matched') if 'matched' in g['runs'] else ('reef',)):
        candidates=[('first/'+k,v,g['contacts'][k]) for k,v in g['runs'].items() if k!='sail']
        candidates.extend((k,v,hits[k]) for k,v in runs.items() if k not in ('sail','base'))
        for src,r,h in candidates:
            if matches(arm,r):
                reuse[arm]=src
                events=[dict(e,amplitude=e.get('amplitude',PROFILES[e['profile']][0]))
                        if e['profile'] is not None else e for e in r['events']]
                runs[arm]=dict(r,events=events)
                hits[arm]=h
                break
        if arm not in runs:
            runs[arm],hits[arm]=integrate(g['scene'],arm)
    return dict(scene=g['scene'],runs=runs,contacts=hits,reused=reuse)


def run(stage):
    snap=digest()
    if stage=='lock':
        assert not (BASE/'blind.json').exists() and not (ROOT/'blind.json').exists()
        assert snap['base']==base('lock')
        save(ROOT/'lock.json',snap)
        return
    assert snap==read('lock')
    start=time.monotonic()
    source=base(stage)
    assert source['weights']==snap['base']
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for i,g in enumerate(pool.map(paired,source['rows']),1):
            rows.append(g)
            if i%24==0:
                print(stage,i,round(time.monotonic()-start,1),flush=True)
    assert snap==digest()
    totals=summary(rows,stage!='history')
    save(ROOT/(stage+'.json'),dict(weights=snap,rows=rows,summary=totals))
    for arm,v in totals.items():
        print(arm,v['states'],v['camera_first'],v['wins'],v['losses'],flush=True)
    if stage=='shift':
        prev=read('blind')
        assert prev['weights']==snap
        save(ROOT/'combined.json',summary(prev['rows']+rows))


if __name__=='__main__':
    for part in sys.argv[1:]:
        run(part)
