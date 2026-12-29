"""Offline OEM replay and score-only diagnostics for frozen Prism experiments.

    python -m d1_mac.prism_replay /path/to/local/outputs
    node d1_mac/prism_replay_frames.cjs /path/to/local/outputs/D1-Prism.html /tmp/frames

The HTML has no network dependency. Physical measurements, landing events,
contact labels and energy are renderer outputs only. Replay neither provides
observations to the controllers nor modifies their predictions.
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
from .p0_meter import LiveMeter
from .p0_replay import archive, assets, compact
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS

PHYSICS = .002
MAX_RANGE = .3
LINKS = [leg+'_'+part for part in ('foot', 'calf') for leg in ('FL','FR','RL','RR')]


class LimbLog:
    """Sample the native collision shapes and the original meter inputs.

    MuJoCo keeps the geometry and contacts of the beginning of the just
    integrated step. The last mj_forward adds one final boundary sample,
    but no energy. Keep all clocks in integer physics steps.
    """

    def __init__(self, rig, bars):
        self.bars = list(bars)
        self.samples = []
        self.hit = None
        self.crossings = {}
        self.airborne = 0
        self.landings = []
        self.meter = LiveMeter(rig.p)
        self.previous_vz = float(rig.p.d.qvel[2])
        m = rig.p.m
        # Use the collision masks, not the drawing meshes or their AABBs.
        def collides(g, b):
            return ((m.geom_contype[g] & m.geom_conaffinity[b]) or
                    (m.geom_conaffinity[g] & m.geom_contype[b]))
        self.pairs = [[(g,b) for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == name
                       for b in bars if collides(g,b)] for name in LINKS]
        if not all(self.pairs) or [set(g for g,b in x) for x in self.pairs[:4]] != [{w} for w in rig.p.w]:
            raise ValueError('Missing or misordered wheel/calf collision groups')
        self.ground = {g for g in range(m.ngeom) if not m.geom_bodyid[g] and g not in bars}
        self.robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == rig.p.b}
        self.original = rig.sensors.record
        rig.sensors.record = self.observe

    def observe(self, p, action):
        self.original(p, action)
        self.meter.record(p)
        self.sample(p)

    def sample(self, p):
        m, d = p.m, p.d
        step = len(self.samples)
        for i, bar in enumerate(self.bars):
            if d.xpos[p.b, 0] >= d.geom_xpos[bar, 0]:
                self.crossings.setdefault(i, step)
        ground = []
        for ci,(a,b) in enumerate(d.contact.geom):
            if self.hit is None and (a in self.bars or b in self.bars):
                bar, link = (a,b) if a in self.bars else (b,a)
                i = self.bars.index(bar)
                self.hit = dict(step=step,index=i,body=m.body(m.geom_bodyid[link]).name,
                                centreStep=self.crossings.get(i),distanceMm=1000*float(d.contact[ci].dist),
                                marginMm=1000*float(d.contact[ci].includemargin))
            if a in self.ground and b in self.robot:
                ground.append(b)
            elif b in self.ground and a in self.robot:
                ground.append(a)
        if self.airborne>100 and ground:
            feet = sorted({m.body(m.geom_bodyid[g]).name for g in ground})
            self.landings.append(dict(step=step,airMs=self.airborne*2,links=feet,
                                      downMps=max(0.,-self.previous_vz),peakTiltDeg=0.))
        self.airborne = 0 if ground else self.airborne+1
        self.previous_vz = float(d.qvel[2])
        if self.landings and step-self.landings[-1]['step']<=120:
            last = self.landings[-1]
            tilt = math.degrees(math.acos(max(-1.,min(1.,float(d.xmat[p.b,8])))))
            last['peakTiltDeg'] = max(last['peakTiltDeg'], tilt)
            last['postMs'] = (step-last['step'])*2
        self.samples.append([min(float(mj.mj_geomDistance(m,d,g,b,MAX_RANGE,None))
                                 for g,b in group) for group in self.pairs])

    def finish(self, p, frames, saved):
        self.sample(p)
        if len(self.samples) != (len(frames)-1)*10 + 1:
            raise ValueError('Physical trace and command clocks diverged')
        if abs(frames[-1]['energy']-saved['end']['joules']) >= 1.e-7:
            raise ValueError('Independent battery meter mismatch')
        if saved['state'] == 'collision':
            if not self.hit or [self.hit['index'], self.hit['body']] not in saved['contacts']:
                raise ValueError('First contact differs from the sealed audit')
        elif self.hit:
            raise ValueError('Contact missing from the sealed audit')
        distances = np.asarray(self.samples)
        timing = dict(firstContact=self.hit, points=len(self.samples), landings=self.landings,
                      minMm=(distances.min(axis=0)*1000).tolist(),
                      rearStep=int(distances[:,2:4].min(axis=1).argmin()),
                      calfStep=int(distances[:,4:8].min(axis=1).argmin()))
        # The offline graph stores 0.1 mm integer units. Contact and
        # unrounded minima in the audit are computed before quantisation.
        return timing, np.rint(10000*distances).astype(int).tolist()


def decision(p, actor):
    record = decisions(p, actor)
    # Capture the decision available *now*, without backfilling earlier poses
    # from the final event list or exposing the scorer to the controller.
    if actor.events:
        event = actor.events[-1]
        key = 'decision' if event.get('decision') else 'early'
        if event.get(key):
            record['choice'] = [len(actor.events)-1, key]
    values = getattr(actor, 'gaps', None)
    if values is not None and getattr(actor,'arm',None)=='vault' and not hasattr(actor,'variant'):
        record['prediction'] = [float(v)*1000 for v in values]
    return record


def check_choices(frames, saved):
    """Pair live decision times with the exact rows from the sealed log."""
    seen = set()
    choices = []
    for f in frames[:-1]:
        if 'choice' not in f:
            continue
        index,key = f['choice']
        if (index,key) in seen:
            continue
        event = saved['actions'][index]
        expected = event['t'] + (.16 if key=='decision' else 0.)
        if not math.isclose(expected, f['t'], abs_tol=1e-8):
            raise ValueError('Candidate clock mismatch')
        val = event[key]
        if not 0<=val['index']<10:
            raise ValueError('Unknown candidate')
        if 'pred' in val and (len(val['pred'])!=10 or not all(len(p)==16 for p in val['pred'])):
            raise ValueError('Missing candidate forecast')
        seen.add((index,key))
        choices.append(dict(t=f['t'],index=index,key=key))
    if seen!={(i,k) for i,e in enumerate(saved['actions']) for k in ('early','decision') if e.get(k)}:
        raise ValueError('Incomplete decision replay')
    return choices


def simulate(scene, mode, trace):
    from .prism_eval import simulate as evaluate
    return evaluate(scene, mode, trace)


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    for policy in (ref, 'prism'):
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
                log = LimbLog(s, bars)
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(decision(p, actor))
            t = len(frames)*DT
            if abs(p.d.time-start-t) > 1.e-8:
                raise ValueError('Control clock drift')
            energy = log.meter.snapshot()['batteryJ']
            power = (energy-frames[-1]['energy'])/DT if frames else 0.
            frames.append(dict(body(s, ids, bars, t), energy=energy, power=power))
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
        report['choices'] = check_choices(frames,saved)
        for event in report['choices']:
            decision_log = saved['actions'][event['index']][event['key']]
            if ('pred' in decision_log)!=(policy=='prism'):
                raise ValueError('Only Prism should supply a full forecast')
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
                split=split, film=film, misses=record.get('misses',[]),
                dataset={'test':'独立测试', 'stress':'加压测试',
                     'archive':'Vault 历史回归', 'dev':'开发集'}[split])


def prior_misses(rows):
    """Vault's published dual-frequency misses used actions executed by Keel.

    Keep the entire set, even if a new action stops before the same obstacle.
    These outcomes must never be attributed to either of the displayed runs.
    """
    misses = {}
    for r in rows:
        scene = r['scene']
        for p in r['predictions']:
            i = p['index']
            rear = p['actual'][1]
            if (p['age'] or scene['motions'][i][-1]!='beat' or rear is None or
                    rear>=.02 or p['predicted'][1]<.02):
                continue
            later = next(d for d in r['predictions'] if d['index']==i and d['age']==8)
            if later['actual'][1]!=rear:
                raise ValueError('Historical Keel reference mismatch')
            misses.setdefault(scene['name'],[]).append(dict(
                index=i,reference='keel',initial=p['predicted'][1],revised=later['predicted'][1],actual=rear))
    all_events = [e for g in misses.values() for e in g]
    if (len(misses),len(all_events),sum(e['revised']>=.02 for e in all_events)) != (28,30,27):
        raise ValueError('Incomplete historical dual-frequency cohort')
    return misses


def contact_type(run):
    if not run['contacts']:
        return ''
    part = run['contacts'][0][1]
    return part[0]+part[2:] if part in LINKS else part


def choose(rows):
    """Select illustrative paired outcomes only after the full evaluation."""
    chosen, seen = [], set()

    def pick(ref, predicate, eligible=('test','stress'), rank=lambda a,b,r:0.):
        options = []
        for split, record in rows:
            name, runs = record['scene']['name'], record['runs']
            if split not in eligible or name in seen or ref not in runs:
                continue
            args = runs['prism'], runs[ref], record
            if predicate(*args):
                options.append((rank(*args),split,record))
        if not options:
            return False
        _, split, record = max(options,key=lambda x:x[0])
        seen.add(record['scene']['name'])
        chosen.append((split,record,ref,True))
        return True

    def won(a,b,r):
        return a['fast'] and not b['fast']

    def lost(a,b,r):
        return b['fast'] and not a['fast']

    def changed(a,b,r):
        return any(e.get('decision',{}).get('index') for e in a['actions'])

    def transfer(a,b,r):
        return bool(a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b))

    def common(a,b,r):
        return a['fast'] and b['fast'] and len(r['scene']['sequence'])>1

    def joules(a,b,r):
        return b['end']['joules']-a['end']['joules']

    for ref in ('vault','rule'):
        pick(ref, won, rank=changed)
        pick(ref, lost, rank=changed)
        pick(ref, common, rank=joules)
        pick(ref, lambda a,b,r: common(a,b,r) and joules(a,b,r)<0., rank=lambda *args:-joules(*args))
    pick('vault', lambda a,b,r: transfer(a,b,r) and a['contacts'][0][0]==b['contacts'][0][0])
    pick('vault', transfer)
    pick('vault', lambda a,b,r: any('calf' in x[1] for x in a['contacts']+b['contacts']))
    pick('vault', lambda a,b,r: a['state']=='fallen')
    pick('vault', lambda a,b,r: a['brake'] and not a['fast'])
    pick('vault', common, ('test',), rank=changed)
    pick('vault', common, ('stress',), rank=changed)
    controls = dict.fromkeys(k for split,r in rows if split=='test' for k in r['runs'])
    for ref in controls:
        if ref in ('prism','vault','rule'):
            continue
        if not pick(ref,lambda a,b,r:a['fast']!=b['fast']):
            pick(ref,common,rank=changed)

    history = ('archive',)
    pick('vault',lambda a,b,r:r.get('misses') and won(a,b,r),history)
    pick('vault',lambda a,b,r:r.get('misses') and lost(a,b,r),history)
    pick('vault',lambda a,b,r:r.get('misses') and transfer(a,b,r),history)
    pick('vault',lambda a,b,r:r.get('misses') and bool(a['contacts']),history)
    pick('vault',lambda a,b,r:r.get('misses') and common(a,b,r),history,rank=changed)
    for split,record in rows:
        name = record['scene']['name']
        if split=='archive' and name not in seen and record.get('misses'):
            chosen.append((split,record,'vault',len(chosen)<12))
            seen.add(name)
    if {ref for _,_,ref,_ in chosen}!=set(controls)-{'prism'}:
        raise ValueError('Missing control comparison')
    if len(chosen)<12 or not any(not r['runs']['prism']['fast'] for _,r,_,_ in chosen):
        raise ValueError('Review the paired selection and retain failure cases')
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
    (out/'D1-Prism.html').write_text(s)
    metrics = dict(lock=lock, dt=DT, physicsDt=PHYSICS, clipMetres=MAX_RANGE,
                   limbOrder=LINKS, meshes=parts, vendorMounts=22,
                   vendorSha256={k:v[1] for k,v in MESHES.items()}, cameraSha256=DIGESTS,
                   htmlSha256=sha256(s.encode()).hexdigest(),
                   rows=[dict(misses=r['misses'],scene=r['scene'], dataset=r['dataset'],split=r['split'],film=r['film'],
                              tracks=[{k:v for k,v in t.items() if k not in ('frames','wheels')}
                                      for t in r['tracks']]) for r in records])
    (out/'D1-Prism-metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in records),flush=True)


def main(out):
    from .prism_eval import digest, read
    from .vault_eval import read as prior
    lock = read('lock')
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test','stress','archive'):
        result = read(split)
        if result['lock'] != lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    history = prior('stress')['rows']
    scenes = {r['scene']['name']:r['scene'] for r in history}
    misses = prior_misses(history)
    for split,r in rows:
        name = r['scene']['name']
        if split=='archive' and name in misses:
            if r['scene']!=scenes[name]:
                raise ValueError('Historical scene mismatch')
            r['misses'] = misses[name]
    selected = choose(rows)
    if {g['scene']['name'] for _,g,_,_ in selected if g.get('misses')}!=set(misses):
        raise ValueError('Missing historical replay')
    print([(g['scene']['name'],ref,film) for _,g,ref,film in selected],flush=True)
    bundle = assets()
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(make, [(bundle[2], item) for item in selected]))
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    write(out, records, bundle, lock)


if __name__=='__main__':
    main(Path(sys.argv[1]))
