"""Exact shared-prefix rollouts of the nine exit-speed parameters on Mac.

Each task owns one MuJoCo state. Branch only when a candidate-dependent action is
about to be applied. No simulation steps are skipped on a branch after it forks.
"""
from copy import copy, deepcopy
from functools import lru_cache
import numpy as np

from .confidence_policy import PLAN
from .confidence_train import TargetAudit, measure
from .efficient_kernel import fast_audit
from .efficient_reference import BASELINE
from .elevation_audit import StairAudit
from .mixed import DT, START, Episode
from .mixed_scene import Sensors
from .robust_audit import records
from .robust_env import build_world, Perturb, DROP
from .timing import TimingDriver
from .timing_eval import Recorder


def velocity(path):
    """Accept only candidate policies whose entire pre-fork policy is unchanged."""
    with np.load(BASELINE,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
        if set(a.files)!=set(b.files):
            raise ValueError('Different policy schema')
        for k in a.files:
            x,y = a[k],b[k]
            if k=='confidence':
                x,y = x[:PLAN],y[:PLAN]
            if x.dtype!=y.dtype or not np.array_equal(x,y):
                raise ValueError('Not a speed-only update: '+k)
        return validate(b['confidence'][PLAN:])


def validate(w):
    if w.shape!=(9,) or not np.isfinite(w).all():
        raise ValueError('Expected nine finite velocity coefficients')
    return w


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as src:
        data = dict(src)
    data['confidence'][PLAN:] = validate(w)
    np.savez(path,**data)


@lru_cache(maxsize=3)
def _template(seed):
    # Never expose a mutable template to the simulator.
    return TimingDriver(seed,BASELINE,d435=True)


@lru_cache(maxsize=1)
def _standard():
    return build_world('clean',0)


class ScheduledSensors(Sensors):
    """Do not raycast packets discarded by the independently seeded link."""
    def depth(self,p,save=False):
        if not save and p.tick%5==0 and self.skip[p.tick//5]:
            # The normal Perturb callback still consumes the exact scheduled draw,
            # accounts for the missing packet and applies the IMU noise.
            return self.missing,None
        return super().depth(p,save)


def begin(meta,audit_type,*,template=None,world=None,drive_m=5.):
    noise = meta['noise_seed']
    scenario = meta['scenario']
    if world is None:
        world = _standard() if scenario in ('clean','sensor') else build_world(scenario,noise)
    sensor = Perturb(scenario,meta.get('sensor_seed',noise))
    driver = Recorder(deepcopy((template or _template)(meta['seed'])),'auto')
    speed = meta['speed']
    brake = START+round(drive_m/speed/DT)
    run = Episode(world,driver,speed,brake,meta['start'],fast_audit(audit_type),sensor,
                  sensor_type=ScheduledSensors)
    # Look at the link's independent random stream, never at terrain, depth or
    # future IMU samples. Nothing about this schedule enters the observations.
    count = (brake+64)//5
    run.sensor.skip = (deepcopy(sensor.loss).random(count)<DROP if sensor.enabled
                       else np.zeros(count,dtype=bool))
    run.sensor.missing = np.empty(0)
    return run


def fork(run):
    p = run.p
    # mjData copy includes solver warm-start, sensor values and integrator state.
    branch = deepcopy(run,{id(p.m):p.m,id(p.d):copy(p.d)})
    terrain = branch.driver.driver.map
    # ConfidenceMap keys histories by Python object identity. The copy has
    # different track identities, including inside the pending camera buffer.
    terrain.history = {id(track):(track,samples) for track,samples in terrain.history.values()}
    return branch


def finish(run):
    while not run.term and run.p.tick < run.brake+60:
        wheel,delta,*_ = run.observe()
        run.advance(wheel,delta)
    row,steps = run.results()
    run.driver.annotate(row,steps)
    row.update(dropped_frames=run.perturb.dropped,camera_frames=run.perturb.frames)
    return row,steps


def group(meta,variants,audit_type):
    """Return one complete episode per variant and the number of shared ticks."""
    if not variants:
        raise ValueError('At least one variant required')
    for w in variants:
        validate(w)
    run = begin(meta,audit_type)
    actor = run.driver.driver.lift
    if len(variants)==1:
        actor.velocity = variants[0].reshape(3,3)
        return [finish(run)],0
    actor.defer_speed = True
    while not run.term and run.p.tick < run.brake+60:
        wheel,delta,*_ = run.observe()
        if actor.pending_speed is not None:
            break
        run.advance(wheel,delta)
    prefix = run.p.tick
    if actor.pending_speed is None:
        # Terminated before any candidate could affect the actions.
        result = finish(run)
        return [deepcopy(result) for _ in variants],prefix
    results = []
    for i,w in enumerate(variants):
        branch = run if i==len(variants)-1 else fork(run)
        lift = branch.driver.driver.lift
        lift.velocity = w.reshape(3,3)
        lift.defer_speed = False
        action = delta.copy()
        lift.apply_speed(action,*lift.pending_speed)
        lift.pending_speed = None
        branch.advance(wheel,action)
        results.append(finish(branch))
    return results,prefix


def train_group(task):
    meta,variants = task
    outcomes,ticks = group(meta,variants,TargetAudit)
    return [measure(row,steps,meta['speed']) for row,steps in outcomes],ticks


def evaluate_group(task):
    meta,modes,variants = task
    outcomes,ticks = group(meta,variants,StairAudit)
    return [records(mode,meta,row,steps)
            for mode,(row,steps) in zip(modes,outcomes,strict=True)],ticks
