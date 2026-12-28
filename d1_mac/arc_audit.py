"""Observer-only postmortem. Replay failures without modifying any control signal."""
from concurrent.futures import ProcessPoolExecutor
import math
import json
from .orbit_trial import trial
from .arc_eval import ROOT,actor,digest
from .select_phase import save


def investigate(job):
    scene,arm,old=job
    log=[]
    contacts=[]
    def trace(s,initial):
        p=s.p
        if initial:
            check=s.sensors.check_contacts
            def audit(plant):
                check(plant)
                if s.sensors.collision and not contacts:
                    for ids in plant.d.contact.geom:
                        if any(g in s.sensors.barriers for g in ids):
                            contacts.append([dict(geom=plant.m.geom(g).name,
                                              body=plant.m.body(plant.m.geom_bodyid[g]).name,
                                              x=float(plant.d.geom_xpos[g,0])) for g in ids])
            s.sensors.check_contacts=audit
        c=s.crossing
        log.append(dict(phase=c.phase if c else None,skill=c.skill if c else None,
                        camera=c.view if c else None,dx=c.dx if c else None,
                        odom=s.sensors.travel.tolist(),velocity=s.sensors.velocity.tolist(),
                        yaw=math.atan2(p.d.xmat[p.b,3],p.d.xmat[p.b,0]),
                        xy=p.d.qpos[:2].tolist(),mode=s.sense.mode))
    result=trial(scene,actor(arm),trace)
    assert result==old
    return dict(name=scene['name'],arm=arm,state=old['state'],end=old['end'],contacts=contacts,
                before=log[-2],after=log[-1],previous_second=log[-51::5])


if __name__=='__main__':
    data=json.loads((ROOT/'history.json').read_text())
    assert digest()==data['weights']
    jobs=[(g['scene'],k,g['runs'][k]) for g in data['rows'] for k in ('arc','orbit')
          if not g['runs'][k]['passed']]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(investigate,jobs))
    for r in rows:
        print(r['name'],r['arm'],r['state'],r['contacts'][:1] or r['before']['odom'])
    save(ROOT/'failures.json',rows)
