"""Paired returns for stair, mixed and ATEC training tasks."""
from functools import lru_cache, partial
import numpy as np

from .continuous_terrain import RouteFinish
from .curriculum_policy import BASELINE, P, CorridorMap, GridControl, validate
from .efficient_rollout import begin
from .hard_rollout import branch_group
from .elevation_audit import StairAudit
from .mixed_scene import course
from .timing import TimingDriver


@lru_cache(maxsize=3)
def template(seed):
    driver = TimingDriver(seed,BASELINE,d435=True)
    driver.map = driver.lift.terrain = driver.lift.prior.terrain = CorridorMap()
    return driver


def scene(m):
    if m['heights']:
        mixed = m['kind']=='mixed'
        world = course(m['kind'],m['noise_seed'],m['grade'],d435=True,
                       stair_geometry=(m['heights'],m['gaps']))
        x = 6.30 if mixed else 2.
        expected = [(x+sum(m['gaps'][:i]),sum(m['heights'][:i+1])) for i in range(4)]
        np.testing.assert_allclose(world.edges,expected,rtol=0.,atol=1.e-10)
        return world,StairAudit,9.4 if mixed else 5.
    from .atec_courses import build
    world = build(m['kind'],m['noise_seed'],level=m['level'],short=m['short'])
    win,drive = ((1.,6.5),7.5) if m['short'] else ((1.,21.),23.)
    return world,partial(RouteFinish,window=win),drive


def result(m,row,steps,drive):
    v = row['traverse_mps']
    bias = None if v is None else (v/m['speed']-1.)*100.
    error = 40. if bias is None else min(40.,abs(bias))
    progress = float(np.clip((row['x_end']-m['start'])/drive,0.,1.))
    stop = int(row['park_pass'] and (bool(steps) or progress>=.90))
    active = row['active_pass'] if steps else None
    hit = int(stop and (not steps or active) and error<=10.)
    air = sum(min(1.,s[a+'_command_air_ms']/36.) for s in steps for a in ('front','rear'))
    lifts = sum(s[a+'_active'] for s in steps for a in ('front','rear'))
    clears = [s[a+'_edge_mm'] for s in steps for a in ('front','rear')]
    margin = sum(np.clip((c if c is not None else -10.)/10.,-1.,1.) for c in clears)
    crossed = sum(s['crossed'] for s in steps)
    reward = (19.*hit+17.*stop+15.*(active or 0)+18.*progress+5.*crossed+4.*lifts
              +2.6*air+2.5*row['steps_active']+.75*margin-.95*error
              -.25*max(0.,row['max_pitch_deg']-16.)-.20*row['max_roll_deg']
              -5.*(1-row['clean']))
    if not steps:
        reward -= 24.*(row.get('traverse_rmse_mps') or 0.)
    return dict(hit=hit,active=active,park=stop,steps_active=row['steps_active'],crossed=crossed,
                progress=progress,speed_actual=v,bias_pct=bias,peak_pitch=row['max_pitch_deg'],
                roll=row['max_roll_deg'],lifts=lifts,air=air,margin=float(margin),reward=float(reward))


def evaluate(task):
    meta,variants = task
    if len(variants)==0:
        raise ValueError('Empty curriculum batch')
    # The first arm must represent the earliest possible divergence. When
    # only some variants enable the road feedback, start each from rest.
    if len({bool(np.any(validate(w)[P:])) for w in variants})>1:
        return [evaluate((meta,[w]))[0][0] for w in variants],0
    world,audit,drive = scene(meta)
    run = begin(meta,audit,template=template,world=world,drive_m=drive)
    lift = run.driver.driver.lift
    lift.handover = GridControl(variants[0])
    rows,ticks = branch_group(run,variants)
    return [result(meta,r,steps,drive) for r,steps in rows],ticks
