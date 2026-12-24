"""Synchronized D1 trajectories and rolling, sensor-derived elevation grids.

    python -m d1_mac.curriculum_replay OUT --weights PATH --audit TERRAIN [--html-only]
"""
import argparse
from functools import partial
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import continuous_terrain as terrain
from .d435_run import digest
from .elevation import DX, DY, SHAPE
from .hard_replay import export
from .robust_replay import ARMS, Encoder, HERE, STEP_MS
from .terrain_replay import Audit

BASELINE = HERE/'results/continuous/fit/final.npz'
HTML = 'D1-Curriculum.html'
GIF = 'D1-Curriculum.gif'
ROUTES = {'mixed_60':'碎路与坡道 · 6 cm', 'stairs_60':'四级 6 cm',
          'stairs_70':'四级 7 cm', 'stairs_80':'四级 8 cm',
          'uneven':'5 / 6 / 7 / 6 cm', 'stairs_100':'四级 10 cm'}
GRID = dict(shape=SHAPE, dx=DX, dy=DY, unknown=255, origin_mm=-120, unit_mm=2,
            reference='Median of nearest observed cross section to x=0 at this control tick.')


class MapRecorder(terrain.Recorder):
    """Read the controller's grid after each update, before advancing physics."""
    def __init__(self, driver, mode):
        super().__init__(driver,mode)
        self.times, self.tiles = [], bytearray()
        self.latest = None

    def step(self,tick,*args):
        action = super().step(tick,*args)
        local = self.driver.map
        if local.last_tick != tick:
            raise ValueError('Grid and pose are not simultaneous')
        tile = quantize(*local.grid())
        if tile != self.latest:
            self.times.append(tick)
            self.tiles.extend(tile)
            self.latest = tile
        return action


def quantize(height,confidence,age):
    """Keep map holes distinct from all measured heights, even after saturation."""
    if height.shape!=SHAPE or age.shape!=SHAPE or confidence.shape!=SHAPE:
        raise ValueError('Unexpected grid shape')
    valid = np.isfinite(height) & (confidence>0) & np.isfinite(age)
    tile = np.full(SHAPE,GRID['unknown'],dtype=np.uint8)
    if valid.any():
        from .elevation import X
        rows = np.flatnonzero(valid.any(axis=1))
        ref = rows[np.argmin(np.abs(X[rows]))]
        base = np.median(height[ref,valid[ref]])
        codes = ((height[valid]-base)*1000.-GRID['origin_mm'])/GRID['unit_mm']
        tile[valid] = np.clip(np.rint(codes),0,254).astype(np.uint8)
    return tile.tobytes()


def select(rows,route):
    """Prefer paired recoveries. Include an actual failure for the limit route."""
    pairs = {}
    for r in rows:
        if r['route']!=route:
            continue
        pair = pairs.setdefault(int(r['case']),{})
        if r['mode'] in pair:
            raise ValueError('Duplicate route case')
        pair[r['mode']] = r
    if not pairs or any(set(p)!=set(ARMS) for p in pairs.values()):
        raise ValueError(f'Unpaired route {route}')
    for p in pairs.values():
        if any(p['after'][k]!=p['before'][k] for k in ('speed','start','seed','layout','brake_tick')):
            raise ValueError('Different approaches')
    totals = {arm:dict(n=len(pairs),**{k:sum(int(p[arm][k]) for p in pairs.values())
                        for k in ('hit','active_pass','park_pass')}) for arm in ARMS}

    def rank(p):
        after,before = p['after'],p['before']
        if route=='stairs_100':
            return -int(after['hit']),-int(after['park_pass']),-int(after['case'])
        delta = lambda k: int(after[k])-int(before[k])
        ratio = float(after['traverse_ratio'] or 'inf')
        return (delta('hit'),int(after['hit']),delta('active_pass'),delta('steps_active'),
                int(after['park_pass']),-abs(ratio-1.),-int(after['case']))

    return max(pairs.values(),key=rank),totals


def reproduce(driver,world,m,audit=Audit,saved=None):
    row,steps,frames = terrain.episode(world,driver,m['speed'],m['brake_tick'],m['start'],
                                       trace=True,trace_depth=False,audit_type=audit)
    driver.annotate(row,steps)
    result = terrain.score(m,row,steps)
    if saved is not None:
        for key,value in result.items():
            expected = saved[key] or None
            if expected is not None and not isinstance(value,str):
                expected = float(expected)
            if value!=expected:
                raise ValueError(f"#{m['case']} {driver.mode} changed {key}: {value} vs {expected}")
    if not driver.times or driver.times[0]!=0 or driver.times[-1]>=len(frames)-1:
        raise ValueError('Unaligned map recording')
    record = dict(result=result,risers=steps,ticks=len(frames),map_updates=len(driver.times),
                  map_sha256=sha256(driver.tiles).hexdigest())
    return frames,record


def encode(encoder,weights,baseline,world,m,selected,audit=Audit):
    scene = dict(profile=world.profile,clips={})
    summary = {}
    for arm,path in zip(ARMS,(weights,baseline),strict=True):
        driver = MapRecorder(terrain.TimingDriver(m['seed'],path,d435=True),arm)
        frames,record = reproduce(driver,world,m,audit,selected[arm] if selected else None)
        if not np.isclose(frames[0]['q'][0],m['start'],rtol=0.,atol=1.e-8):
            raise ValueError('Initial position changed')
        for i,f in enumerate(frames[:-1]):
            target = m['speed'] if terrain.START<=i<m['brake_tick'] else 0.
            if not np.isclose(f['target'],target,rtol=0.,atol=1.e-7):
                raise ValueError('Speed instruction changed')
        summary[arm] = record
        clip = scene['clips'][arm] = encoder.clip(frames,world.profile) | record
        clip['map'] = dict(offset=len(encoder.binary),ticks=driver.times,**GRID)
        encoder.binary.extend(driver.tiles)
    # Derive the skip point exclusively from the measured trajectory.
    rows = scene['clips']['after']['rows']
    focus = next((i for i,r in enumerate(rows) if r[0]>=m['window_start_m']-.47),0)
    scene['focus'] = summary['focus'] = focus
    return scene,summary


def slope_replays(encoder,report,scenes,weights,baseline):
    """Two standalone short ATEC probes. Only the constant-height centre strip is drawn."""
    from .atec_courses import build
    for route,name in [('hf_pyramid_slope','ATEC 正坡'),('hf_pyramid_slope_inv','ATEC 反坡')]:
        m = dict(case=route,route=route,kind='slope',seed=42,speed=.6,start=0.,layout=0,
                 drive_m=7.5,brake_tick=terrain.START+round(7.5/.6/terrain.DT),risers=0,
                 window_start_m=1.,window_end_m=6.5)
        world = build(route,seed=0,level=1.,short=True)
        audit = partial(terrain.RouteFinish,window=(1.,6.5))
        scene,summary = encode(encoder,weights,baseline,world,m,None,audit)
        # The short ATEC field is exactly planar within the central 2.6 m strip.
        # Coalesce only collinear facets to avoid needless textures for this strip.
        profile = []
        for x,z in scene['profile']:
            if len(profile)>1:
                (a,ha),(b,hb) = profile[-2:]
                if abs((hb-ha)*(x-b)-(z-hb)*(b-a))<1.e-10:
                    profile.pop()
            profile.append((x,z))
        if not np.allclose(world.ground(np.arange(1.,7.,.01)),
                           np.interp(np.arange(1.,7.,.01),*zip(*profile)),rtol=0.,atol=1.e-8):
            raise ValueError('Short slope differs from the recorded course')
        scene.update(profile=profile,width=2.6)
        scenes[route],report['scenes'][route] = scene,summary
        peak = max(profile,key=lambda p:abs(p[1]))[1]
        report['cases'][route] = dict(m,name=name,counts=None,peak=peak,short=True,level=1.)
        print(route,round(peak,3),*(summary[a]['result']['failure'] or 'hit' for a in ('before','after')),
              flush=True)


def prioritize(report,scenes):
    """The initial view and GIF share one recovered pair when available."""
    for route in ('mixed_60','stairs_80','stairs_70','uneven','stairs_60'):
        result = report['scenes'][route]
        if result['after']['result']['hit'] and not result['before']['result']['hit']:
            for table in (report['scenes'],report['cases'],scenes):
                ordered = {route:table[route],**table}
                table.clear()
                table.update(ordered)
            return


def demo(out,weights,audit,*,baseline=BASELINE,atec=False):
    hashes = dict(before_sha256=digest(baseline),after_sha256=digest(weights))
    reference = json.loads((audit/'summary.json').read_text())
    if any(reference[k]!=v for k,v in hashes.items()):
        raise ValueError('Wrong terrain evaluation for either policy')
    with (audit/'episodes.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    specs = {m['case']:m for m in terrain.cases()}
    encoder = Encoder()
    report = dict(**hashes,grid=GRID,cases={},scenes={})
    scenes = {}
    for route,name in ROUTES.items():
        pair,totals = select(rows,route)
        for arm,stats in totals.items():
            saved = reference['routes'][route][arm]
            if any(v!=saved['trials' if k=='n' else k] for k,v in stats.items()):
                raise ValueError('Incorrect route denominator')
        m = specs[int(pair['after']['case'])]
        kind,grade,heights,gaps = terrain.ROUTES[route]
        geometry = tuple(tuple(n/1000. for n in values) for values in (heights,gaps))
        world = terrain.course(kind,seed=m['layout'],grade=grade,d435=True,stair_geometry=geometry)
        report['cases'][route] = dict(m,name=name,counts=totals)
        scenes[route],report['scenes'][route] = encode(encoder,weights,baseline,world,m,pair)
        print(route,m['case'],*(f"{a} {totals[a]['hit']}/{totals[a]['n']} ({pair[a]['failure'] or 'hit'})"
                               for a in ('before','after')),flush=True)
    prioritize(report,scenes)
    if atec:
        slope_replays(encoder,report,scenes,weights,baseline)
    if digest(weights)!=hashes['after_sha256'] or digest(baseline)!=hashes['before_sha256']:
        raise ValueError('Policy changed during replay')
    encoder.write(out,report,scenes,HTML)
    page = out/HTML
    page.write_text(player(page.read_text()))
    return report


def player(source):
    """Reuse the local Three.js engine and license from the paired player."""
    head = source[:source.index('<style>')].replace('抗扰策略对照','多地形课程训练')
    config = source[source.index('<script>'):source.index('function outcome(')]
    engine = source[source.index('async function main()'):source.index(' const frontColor=')]
    engine = (engine.replace('const points=meta.scenes[stage].profile;',
                    'const {profile:points,width:spanY=3.30}=meta.scenes[stage];')
              .replace('len,3.30','len,spanY').replace(',-1.65,',',-spanY/2,'))
    controls,script = (HERE/'curriculum_player.html').read_text().split('<!-- ENGINE -->')
    return head + controls + config + engine + script


def timeline(scene):
    """Replay mixed terrain quickly, then slow the actual stair flight."""
    ticks = max(scene[a]['ticks'] for a in ARMS)
    focus = scene['focus']
    final = max((s['cross_ms'] or 0 for arm in ARMS for s in scene[arm]['risers']),default=0)
    end = min(ticks-1,max(focus+110,round(final/STEP_MS)+12))
    keys = sorted(set([*range(0,focus,15),*range(focus,end,3),*range(end,ticks,12),ticks-1]))
    frames = [dict(ms=t*STEP_MS,rate=round((u-t)*STEP_MS/100.,2),duration=100)
              for t,u in zip(keys,keys[1:])]
    frames.append(dict(ms=keys[-1]*STEP_MS,rate=0.,duration=1000))
    at = scene['after']['risers'][1]['cross_ms']
    preview = round((at or ((focus+70)*STEP_MS))/STEP_MS)*STEP_MS
    return frames,min(preview,frames[-1]['ms'])


def capture(out,report):
    scene = next(iter(report['scenes'].values()))
    export(out,HTML,GIF,*timeline(scene))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=BASELINE)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--html-only',action='store_true')
    p.add_argument('--atec',action='store_true',help='Include short ATEC slope probes')
    args = p.parse_args()
    recorded = demo(args.out,args.weights,args.audit,baseline=args.baseline,atec=args.atec)
    if not args.html_only:
        capture(args.out,recorded)
