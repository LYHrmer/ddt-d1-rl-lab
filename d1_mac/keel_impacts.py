"""Descriptive failure review only. Replay frozen collisions, never select policies."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import mujoco as mj
from .keel_eval import digest, read, save, simulate


def inspect(row):
    reference = row['runs']['keel']
    index, name = reference['contacts'][0]
    event = reference['actions'][index] if index < len(reference['actions']) else {}
    phase = 'extendRear' if name[0] == 'R' else 'extendFront'
    extend = round(event['t'] * 500) + 10 * event[phase] if phase in event else None
    info = dict(name=row['scene']['name'], index=index, body=name,
                airAtCentre=reference['rails'][index].get('airAtCentre'),
                reason=reference['reason'], extendStep=extend)
    trace = []
    def capture(s, actor, first):
        if first:
            original = s.sensors.record
            audit = original.__self__
            bar = audit.ids[index]
            p = s.p
            parts = [i for i in audit.parts if p.m.body(p.m.geom_bodyid[i]).name == name]
            assert parts
            def sample(step):
                if 'contactStep' in info:
                    return
                gap = min(float(mj.mj_geomDistance(p.m, p.d, i, bar, 5., None)) for i in parts)
                if extend is not None and step in (extend, extend+10):
                    info['commandGap' if step == extend else 'delayedGap'] = gap
                if p.d.qpos[0] >= p.d.geom_xpos[bar, 0]:
                    info.setdefault('centreStep', step)
                if any((a == bar and b in parts) or (b == bar and a in parts)
                       for a, b in p.d.contact.geom):
                    info.update(contactStep=step, contactGap=gap, lastGaps=trace[-10:])
                    return
                trace.append([step, gap])
            def observe(plant, action):
                step = audit.clock
                original(plant, action)
                sample(step)
            s.sensors.record = observe
            trace_boundary.append(lambda: sample(audit.clock))
        elif s.sensors.collision:
            trace_boundary[0]()
    trace_boundary = []
    assert simulate(row['scene'], 'keel', capture) == reference
    assert 'contactStep' in info
    return info


if __name__ == '__main__':
    lock = read('lock')
    assert lock == digest()
    collisions = [r for part in ('test', 'stress') for r in read(part)['rows']
                  if r['runs']['keel']['state'] == 'collision']
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(inspect, collisions))
    assert digest() == lock
    save('impacts.json', dict(lock=lock, postHoc=True, stepSeconds=.002, distanceUnit='m', rows=rows))
    print(Counter(r['body'] for r in rows))
