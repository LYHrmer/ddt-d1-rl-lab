"""Share the exact state up to the last snapshot before a sensor-triggered adjustment."""
from copy import deepcopy
from functools import lru_cache
from .confidence_train import TargetAudit, measure
from .efficient_rollout import begin, finish, fork
from .elevation_audit import StairAudit
from .hard_policy import BASELINE, Handover, validate, velocity
from .robust_audit import records
from .timing import TimingDriver


@lru_cache(maxsize=3)
def _template(seed):
    return TimingDriver(seed,BASELINE,d435=True)


def group(meta,variants,audit_type):
    if len(variants)==0:
        raise ValueError('No policies')
    for w in variants:
        validate(w)
    run = begin(meta,audit_type,template=_template)
    lift = run.driver.driver.lift
    lift.handover = Handover(variants[0])
    return branch_group(run,variants)


def branch_group(run,variants):
    head = run.driver.driver.lift.handover
    if len(variants)==1:
        return [finish(run)],0
    snapshot = None
    while not run.term and run.p.tick < run.brake+60 and not head.engaged:
        # Record before observation so the camera callback and planning step
        # are replayed on every branch, even on late or missing packets.
        if run.p.tick%60==0:
            snapshot = fork(run)
        wheel,delta,*_ = run.observe()
        run.advance(wheel,delta)
    first = finish(run)
    if not head.engaged:
        return [deepcopy(first) for _ in variants],run.p.tick
    prefix = snapshot.p.tick
    results = [first]
    for i,w in enumerate(variants[1:],1):
        branch = snapshot if i==len(variants)-1 else fork(snapshot)
        branch.driver.driver.lift.handover.set_weights(w)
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
