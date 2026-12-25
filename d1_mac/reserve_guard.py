"""Estimate when to enable recovery from paired archived returns, before rollout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .grip_reserve import Reserve
from .reserve_cases import ROOT, archive, evaluate
from .reserve_context import context


class Decision(Exception):
    pass


def first(c):
    class Probe(Reserve):
        def step(self,body,speed,edges,delta,axle,force):
            out=super().step(body,speed,edges,delta,axle,force)
            if self.reserve_steps:
                raise Decision(context(self,body,speed,axle,force))
            return out
    try:evaluate(c,lambda:Probe(action=np.zeros(16)))
    except Decision as d:return d.args[0]
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        rows=[]
        for x in pool.map(first,archive()):
            rows.append(x)
            if len(rows)%40==0:print(len(rows),flush=True)
    (a.work/'features.json').write_text(json.dumps(rows))
if __name__=='__main__':main()
