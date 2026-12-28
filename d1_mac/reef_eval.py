"""Pre-registered full-course outcomes. All trajectories use Sail's unchanged grader."""
import json,hashlib,time,sys
from concurrent.futures import ProcessPoolExecutor
from .sail_eval import digest as previous,read as old,summary as summarize
from .sail_trial import trial
from .reef_data import generate
from .reef_policy import ROOT,Reef,Sail
from .select_phase import save

NEW=('reef','sail','rule','matched','safety','amplitude','gate','speed')
ARCHIVE=dict(history=['history'],legacy=['legacy'],regress=['blind','shift'])


def digest():
    files=[ROOT/(k+'.jsonl') for k in ('train','dev')]+[ROOT/'policy.json']
    files+=[ROOT.parent.parent/(k+'.py') for k in ('reef_data','reef_policy','reef_fit','reef_eval')]
    return dict(sail=previous(),reef={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def read(stage):
    return json.loads((ROOT/(stage+'.json')).read_text())


def actor(arm):
    return Sail() if arm=='sail' else Reef(variant=arm)


def matches(a,r):
    if not all(a.align(e['state'])==e['align'] for e in r['approaches']):
        return False
    for e in r['events']:
        a.sweep=e['sweep']
        a.wall=e['wall']
        if a.choose(e['obs'])!=e['a'] or a.config!=e['profile']:
            return False
        if a.config is None and 'tail' in e and a.pace(e['tail'])!=e['return']:
            return False
    return True


def integrate(scene,arm):
    # Observer kept strictly downstream of the existing contact scorer.
    contacts=[]
    def trace(s,initial):
        if not initial:
            return
        original=s.sensors.check_contacts
        def check(p):
            original(p)
            if s.sensors.collision and not contacts:
                for ids in p.d.contact.geom:
                    for obstacle,link in (ids,ids[::-1]):
                        if obstacle in s.sensors.barriers:
                            i=int(p.m.geom(obstacle).name.split('_')[-1])
                            contacts.append(dict(index=i,kind=s.world.boxes[i]['kind'],
                                                 link=p.m.body(p.m.geom_bodyid[link]).name))
        s.sensors.check_contacts=check
    r=trial(scene,actor(arm),trace)
    return r,contacts


def paired(job):
    scene,archived=job
    runs={}
    reuse={}
    hits={}
    for arm in (('reef','sail') if archived else NEW):
        if arm=='sail' and archived:
            runs[arm],hits[arm]=archived
            continue
        if arm not in ('reef','sail'):
            for src,r in runs.items():
                if src!='sail' and matches(actor(arm),r):
                    runs[arm],hits[arm]=r,hits[src]
                    reuse[arm]=src
                    break
        if arm not in runs:
            runs[arm],hits[arm]=integrate(scene,arm)
    return dict(scene=scene,runs=runs,reused=reuse,contacts=hits)


def summary(rows,paired=True):
    # Adapt the tested Sail bootstrap without changing its sampling unit.
    mapped=[dict(runs={('sail' if k=='reef' else 'previous' if k=='sail' else k):r
                       for k,r in g['runs'].items()}) for g in rows]
    result=summarize(mapped,paired)
    result['reef']=result.pop('sail')
    result['sail']=result.pop('previous')
    for arm,record in result.items():
        for key in ('t','joules'):
            if key in record:
                record[key]['reef']=record[key].pop('sail')
        hits=[g['contacts'][arm] for g in rows if g['contacts'][arm]]
        record['camera_first']=sum(h[0]['link']=='d435' for h in hits)
        record['wall_first']=sum(h[0]['kind']=='wall' for h in hits)
    return result


def jobs(stage):
    if stage in ARCHIVE:
        contacts={e['name']:e['contacts'] for e in old('diagnosis')['cases']}
        for name in ARCHIVE[stage]:
            for g in old(name)['rows']:
                yield g['scene'],(g['runs']['sail'],contacts.get(g['scene']['name'],[]))
    else:
        for row in generate(stage):
            yield row,None


def run(stage):
    snapshot=digest()
    if stage=='lock':
        if any((ROOT/(s+'.json')).exists() for s in ('blind','shift')):
            raise RuntimeError('Test set already open')
        save(ROOT/'lock.json',snapshot)
        return
    assert snapshot==read('lock')
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(8) as pool:
        for i,g in enumerate(pool.map(paired,jobs(stage)),1):
            rows.append(g)
            if i%12==0:
                print(stage,i,round(time.monotonic()-start,1),flush=True)
    assert snapshot==digest()
    totals=summary(rows,stage!='history')
    save(ROOT/(stage+'.json'),dict(weights=snapshot,rows=rows,summary=totals))
    for k,v in totals.items():
        print(k,v['states'],v['camera_first'],v['wins'],v['losses'],flush=True)
    if stage=='shift':
        prev=read('blind')
        assert prev['weights']==snapshot
        save(ROOT/'combined.json',summary(prev['rows']+rows))


if __name__=='__main__':
    for stage in sys.argv[1:]:
        run(stage)
