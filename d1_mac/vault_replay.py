"""Replay sealed Vault outcomes and the 16 prior Keel hind-wheel collisions.

    python -m d1_mac.vault_replay /path/to/local/outputs
    node d1_mac/vault_replay_frames.cjs /path/to/local/outputs/D1-Vault.html /tmp/frames

The player embeds OEM meshes locally. The smaller metrics file omits pose and
clearance streams. None of these diagnostic measurements go to any controller.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from .axis_replay import DT, audit, body
from .keel_replay import decisions
from .p0_replay import archive, assets, compact
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS

PHYSICS = .002
MAX_RANGE = .3
REAR = ('RL_foot', 'RR_foot')


class WheelLog:
    """Observe collision geometry *after* the normal physics scorer runs.

    Distances are from each wheel collision shape to the nearest obstacle,
    clipped above 300 mm. At the final boundary mj_forward can reveal one
    more contact after the last mj_step. Include that sample as well.
    """
    def __init__(self, rig, bars):
        self.bars = list(bars)
        self.samples = []
        self.hit = None
        self.first_crossing = {}
        self.original = rig.sensors.record
        rig.sensors.record = self.observe
        names = [rig.p.m.body(rig.p.m.geom_bodyid[w]).name for w in rig.p.w]
        if names != ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']:
            raise ValueError('Incorrect wheel order')

    def observe(self, p, action):
        self.original(p, action)
        self.sample(p)

    def sample(self, p):
        m, d = p.m, p.d
        step = len(self.samples)
        for i, bar in enumerate(self.bars):
            if d.qpos[0] >= d.geom_xpos[bar, 0]:
                self.first_crossing.setdefault(i, step)
        if self.hit is None:
            for a, b in d.contact.geom:
                if a in self.bars or b in self.bars:
                    bar, link = (a,b) if a in self.bars else (b,a)
                    i = self.bars.index(bar)
                    self.hit = dict(step=step, index=i, body=m.body(m.geom_bodyid[link]).name,
                                    centreStep=self.first_crossing.get(i))
                    break
        self.samples.append([min(float(mj.mj_geomDistance(m, d, w, b, MAX_RANGE, None))
                                 for b in self.bars) for w in p.w])

    def finish(self, p, frames, saved):
        self.sample(p)
        if len(self.samples) != (len(frames)-1)*10 + 1:
            raise ValueError('Physical trace and command clocks diverged')
        if saved['state'] == 'collision':
            if not self.hit or [self.hit['index'], self.hit['body']] not in saved['contacts']:
                raise ValueError('First contact differs from the sealed audit')
        elif self.hit:
            raise ValueError('Contact missing from the sealed audit')
        distances = np.asarray(self.samples)
        timing = dict(firstContact=self.hit, points=len(self.samples),
                      minMm=(distances.min(axis=0)*1000).tolist(),
                      rearStep=int(distances[:,2:].min(axis=1).argmin()))
        # Stored in tenths of a millimetre. The minima above retain the
        # original precision. No rounding is applied to the contact flag.
        return timing, np.rint(10000*distances).astype(int).tolist()


def decision(p, actor):
    record = decisions(p, actor)
    values = getattr(actor, 'gaps', None)
    if values is not None and actor.arm == 'no_gap':
        values = actor.means
    if values is not None and actor.arm == 'rule':
        values = None
    record['prediction'] = None if values is None else [float(v)*1000 for v in values]
    return record


def simulate(scene, mode, trace):
    from .vault_eval import simulate as evaluate
    return evaluate(scene, mode, trace)


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    for policy in (ref, 'vault'):
        frames, bars = [], []
        ids = start = log = plant = None

        def capture(s, actor, first):
            nonlocal env, ids, start, log, plant
            p, model = s.p, s.p.m
            if first:
                plant, start = p, p.d.time
                snapshot = s.snapshot()
                current = {k: snapshot[k] for k in ('course','profile','width','goal','boxes','surfaces')}
                if env is not None and env != current:
                    raise ValueError('Environment mismatch')
                env = current
                ids = np.flatnonzero((model.geom_group == 2) &
                                     (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
                vendor = [i for i in ids if not model.body(model.geom_bodyid[i]).name.startswith('d435')]
                if len(vendor) != 22 or len(set(model.geom_dataid[vendor])) != 11:
                    raise ValueError('Missing D1 manufacturer mesh or mount')
                if len(ids) != parts or any(b['kind'] != 'hurdle' for b in current['boxes']):
                    raise ValueError('Unexpected collision scene')
                bars.extend(model.geom('barrier_' + str(i)).id for i in range(len(current['boxes'])))
                log = WheelLog(s, bars)
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(decision(p, actor))
            t = len(frames)*DT
            if abs(p.d.time-start-t) > 1.e-8:
                raise ValueError('Control clock drift')
            frames.append(body(s, ids, bars, t))
            if first and frames[-1]['poses'] != snapshot['poses']:
                raise ValueError('Visual pose order differs from the D1 assembly')

        outcome = simulate(scene, policy, capture)
        saved = record['runs'][policy]
        if abs(outcome['end']['joules']-saved['end']['joules']) >= 1.e-7:
            raise ValueError('Energy mismatch')
        outcome['end']['joules'] = saved['end']['joules']
        if json.loads(compact(outcome)) != saved:
            raise ValueError(f"Replay drift for {scene['name']} / {policy}")
        if any(abs(frames[-1][key]-saved['end'][key]) > 1.e-8 for key in ('x','y','t')):
            raise ValueError('Terminal pose or timing mismatch')
        report = audit(frames)
        report['wheels'], wheels = log.finish(plant, frames, saved)
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        tracks.append(dict(policy=policy, frames=frames, wheels=wheels, seconds=frames[-1]['t'],
                           audit=report, **saved))
    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or obstacle mismatch')
    moving = np.ptp([f['railX'] for f in left+right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, film=film, dataset={'test':'独立测试', 'stress':'加压测试',
                     'archive':'Keel 历史回归', 'dev':'开发集'}[split])


def rear_hit(run):
    return any(body in REAR for _,body in run['contacts'])


def choose(rows):
    """Select demonstrations after the evaluation. Do not use these for score estimates."""
    chosen, seen = [], set()

    def pick(ref, predicate, eligible=('test','stress')):
        for split, record in rows:
            scene, runs = record['scene'], record['runs']
            if split not in eligible or scene['name'] in seen or ref not in runs:
                continue
            if predicate(runs['vault'], runs[ref], scene):
                chosen.append((split, record, ref, True))
                seen.add(scene['name'])
                return True
        return False

    def win(a,b,r):
        return a['fast'] and not b['fast']

    def loss(a,b,r):
        return b['fast'] and not a['fast']

    if not pick('keel', lambda a,b,r: win(a,b,r) and rear_hit(b)):
        pick('keel', win)
    if not pick('keel', lambda a,b,r: a['fast'] and b['fast'] and len(r['sequence'])>1, ('stress',)):
        pick('keel', lambda a,b,r: a['fast'] and b['fast'])
    pick('keel', loss)
    if not pick('rule', win):
        pick('rule', lambda a,b,r: a['fast'] and b['fast'])
    pick('rule', loss)
    for ref in ('shared','no_gap','no_timing','no_delay','no_preview','initial'):
        if not pick(ref, lambda a,b,r: a['fast'] != b['fast']):
            pick(ref, lambda a,b,r: a['fast'])
    pick('keel', lambda a,b,r: rear_hit(a))
    pick('keel', lambda a,b,r: a['brake'] and not a['fast'])
    if not any(not g['runs']['vault']['fast'] for _,g,_,_ in chosen):
        pick('keel', lambda a,b,r: not a['fast'])

    history = ('archive',)
    pick('keel', lambda a,b,r: rear_hit(b) and a['fast'], history)
    pick('keel', lambda a,b,r: rear_hit(b) and not a['fast'], history)
    pick('keel', lambda a,b,r: rear_hit(b) and rear_hit(a), history)
    pick('keel', loss, history)
    for split, record in rows:
        name = record['scene']['name']
        if split=='archive' and name not in seen and rear_hit(record['runs']['keel']):
            chosen.append((split, record, 'keel', len(chosen)<12))
            seen.add(name)
    if len(chosen)<12:
        raise ValueError('Not enough matched demonstrations')
    return chosen


def write(out, records, bundle, lock):
    source, license_text, parts = bundle
    s = Path(__file__).with_suffix('.html').read_text()
    for token, value in [('__THREE_LICENSE__',license_text), ('__RENDER__',source),
                         ('__TRACES__',archive(compact(records).encode()))]:
        if s.count(token) != 1:
            raise ValueError('Replay template changed at ' + token)
        s = s.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Vault.html').write_text(s)
    metrics = dict(lock=lock, dt=DT, physicsDt=PHYSICS, clipMetres=MAX_RANGE,
                   wheelOrder=['FL','FR','RL','RR'], meshes=parts, vendorMounts=22,
                   vendorSha256={k:v[1] for k,v in MESHES.items()}, cameraSha256=DIGESTS,
                   htmlSha256=sha256(s.encode()).hexdigest(),
                   rows=[dict(scene=r['scene'], dataset=r['dataset'],split=r['split'],film=r['film'],
                              tracks=[{k:v for k,v in t.items() if k not in ('frames','wheels')}
                                      for t in r['tracks']]) for r in records])
    (out/'D1-Vault-metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in records),flush=True)


def main(out):
    from .vault_eval import digest, read
    from .keel_eval import read as prior
    lock = read('lock')
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test','stress','archive'):
        result = read(split)
        if result['lock'] != lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    selected = choose(rows)
    print([(g['scene']['name'],ref,film) for _,g,ref,film in selected],flush=True)
    bundle = assets()
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(make, [(bundle[2], item) for item in selected]))
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    historical = {r['name']:r['tracks'][0]['audit']['wheels']['firstContact'] for r in records
                  if r['split']=='archive' and rear_hit(r['tracks'][0])}
    impacts = {r['name']:r for r in prior('impacts')['rows'] if r['body'] in REAR}
    if set(historical) != set(impacts):
        raise ValueError('Not all historical hind-wheel collisions are present')
    for name, hit in historical.items():
        r = impacts[name]
        if (hit['step'],hit['body'],hit['index']) != (r['contactStep'],r['body'],r['index']):
            raise ValueError('Historical contact mismatch for ' + name)
    write(out, records, bundle, lock)


if __name__=='__main__':
    main(Path(sys.argv[1]))
