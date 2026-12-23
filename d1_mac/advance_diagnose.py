"""Repeat the published 5 x 5 sensitivity grid around the stalled approach."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .advance_policy import BASELINE
from .advance_train import MotionAudit, motion
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_diagnose import neighborhood


class FrontAudit(MotionAudit):
    """Net drive-axis impulse on the front wheels from each step, before crossing."""
    def __init__(self,*args):
        super().__init__(*args)
        self.front = {step:0. for step in self.stairs}

    def pre_contact(self,p,i,step,j):
        super().pre_contact(p,i,step,j)
        if j < 2:
            contact = p.d.contact[i]
            sign = 1. if contact.geom2==p.w[j] else -1.
            # mj_contactForce is in the contact frame, acting on geom2.
            self.front[step] += .002*sign*float(contact.frame[::3] @ self.force[:3])

    def metrics(self,p,term):
        return dict(super().metrics(p,term),xs=self.xs,
                    front3_jx_ns=self.front[self.stairs[2]])


def measure(task):
    path,mode,index,(_,seed,speed,x) = task
    row,steps,_ = run_episode(path,seed,speed,x,audit_type=FrontAudit)
    r = motion(row,steps,row.pop('xs'))
    return dict(index=index,mode=mode,speed=speed,x=x,seed=seed,**r,
                front3_jx_ns=row['front3_jx_ns'],front3_edge_ms=steps[2]['front_edge_ms'],
                rear2_flex_ms=steps[1]['rear_flex_ms'],rear2_edge_ms=steps[1]['rear_edge_ms'],
                rear2_air_ms=steps[1]['rear_command_air_ms'],
                rear2_support_ms=steps[1]['rear_support_ms'],
                rear2_precontact_ms=steps[1]['rear_precontact_ms'],
                rear2_free=steps[1]['rear_free'],rear2_accumulated_ns=steps[1]['rear_upward_impulse_ns'])


def fixed_speed():
    """Unrounded 0.590 m/s at 17 known distances for each of the three P1 actors."""
    for seed in (41,42,43):
        for i in range(17):
            yield 'mid',seed,.590,.35-.70*i/16


def diagnose(destination,weights,jobs,exact=False,baseline=BASELINE):
    suite = fixed_speed() if exact else neighborhood()
    tasks = [(p,m,i,s) for i,s in enumerate(suite)
             for p,m in ((baseline,'before'),(weights,'after'))]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(measure,tasks))
    destination.parent.mkdir(parents=True,exist_ok=True)
    write_csv(destination,rows)
    for mode in ('before','after'):
        group = [r for r in rows if r['mode']==mode]
        print(mode,len(group),sum(r['active'] for r in group),sum(r['hit'] for r in group),
              'first trial' if exact else 'case 3353',group[0],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--exact',action='store_true',help='Use an independent fixed 0.590 m/s grid')
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    args = parser.parse_args()
    diagnose(args.destination,args.weights,args.jobs,args.exact,args.baseline)
