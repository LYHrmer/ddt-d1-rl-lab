"""Matched training branches, and direct runs of both historical and current actors."""
from functools import lru_cache

from .confidence_train import TargetAudit, measure
from .continuous_policy import BASELINE, Continuous, validate, velocity
from .efficient_rollout import begin, finish
from .elevation_audit import StairAudit
from .hard_rollout import branch_group
from .mixed_scene import course
from .robust_audit import records
from .timing import TimingDriver


@lru_cache(maxsize=3)
def _template(seed):
    return TimingDriver(seed,BASELINE,d435=True)


def setup(meta,audit):
    world = None
    mixed = meta.get('mixed',False)
    if meta.get('layout') is not None:
        world = course('mixed' if mixed else 'stairs',seed=meta['noise_seed'],
                       grade=meta['grade'],d435=True,stair_geometry=meta['layout'])
    return begin(meta,audit,template=_template,world=world,drive_m=9.4 if mixed else 5.)


def group(meta,variants,audit_type):
    if len(variants)==0:
        raise ValueError('Empty candidate set')
    if any(w is None for w in variants):
        rows = []
        for w in variants:
            run = setup(meta,audit_type)
            if w is not None:
                run.driver.driver.lift.handover = Continuous(w)
            rows.append(finish(run))
        return rows,0
    for w in variants:
        validate(w)
    run = setup(meta,audit_type)
    run.driver.driver.lift.handover = Continuous(variants[0])
    return branch_group(run,variants)


def train_group(task):
    meta,variants = task
    outcomes,ticks = group(meta,variants,TargetAudit)
    return [measure(row,steps,meta['speed']) for row,steps in outcomes],ticks


def evaluate_group(task):
    meta,modes,variants = task
    outcomes,ticks = group(meta,variants,StairAudit)
    return [records(mode,meta,row,steps)
            for mode,(row,steps) in zip(modes,outcomes,strict=True)],ticks
