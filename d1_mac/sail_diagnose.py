"""Post-test interventions only. Never used for fitting or release selection."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .sail_eval import read,digest,ROOT,save
from .sail_policy import Sail
from .sail_trial import trial


def diagnose(g):
    row=g['scene']
    k=row['decision']
    r=g['runs']['sail']
    e=r['events'][k]
    assert not r['passed'] and e['a'] in (3,4)
    contacts=[]
    def monitor(s,initial):
        if initial:
            original=s.sensors.check_contacts
            def observe(p):
                original(p)
                if not s.sensors.collision or contacts:
                    return
                for ids in p.d.contact.geom:
                    for obstacle,link in (ids,ids[::-1]):
                        if obstacle in s.sensors.barriers:
                            i=int(p.m.geom(obstacle).name.split('_')[-1])
                            contacts.append(dict(index=i,kind=s.world.boxes[i]['kind'],
                                                 link=p.m.body(p.m.geom_bodyid[link]).name))
            s.sensors.check_contacts=observe
    check=trial(row,Sail(),monitor)
    assert check==r
    other=trial(row,Sail(side=(k,7-e['a'])))
    point=other['events'][k]
    assert point['obs']==e['obs'] and point['sweep']==e['sweep']
    return dict(name=row['name'],chosen=e['a'],contacts=contacts,other=other)


if __name__=='__main__':
    rows=[]
    for split in ('blind','shift'):
        d=read(split)
        assert d['weights']==digest()
        rows.extend(g for g in d['rows'] if not g['runs']['sail']['passed'])
    with ProcessPoolExecutor(6) as pool:
        cases=list(pool.map(diagnose,rows))
    save(ROOT/'diagnosis.json',dict(weights=digest(),cases=cases))
    print(Counter((r['contacts'][0]['kind'] if r['contacts'] else 'unknown',r['other']['state']) for r in cases))
