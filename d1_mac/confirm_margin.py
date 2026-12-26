"""Additional paired replication for the frozen controller. No search or fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from .grip_axle import Axle
from .reserve_cases import fresh
from .margin_cases import measure,ROOT
from .test_margin import report,write,evaluate

SEED=8031502


def pair(c):
    baseline,_=measure(c,Axle)
    return evaluate(dict(c,batch='replicate',previous=baseline))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    policy=ROOT/'policy.json'
    before=sha256(policy.read_bytes()).hexdigest()
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(pair,fresh(SEED,n=192)):
            rows.append(r)
            if len(rows)%48==0:print(len(rows),flush=True)
    if sha256(policy.read_bytes()).hexdigest()!=before:raise ValueError('Policy changed during replication')
    groups={'all':report(rows),'fresh':report(rows[:192]),'moving':report(rows[192:])}
    write('replication.json',dict(reference='7ccd2de',policy_sha256=before,seeds=[SEED,SEED+1],groups=groups,rows=rows))
    print([(k,s['previous']['passed'],s['current']['passed']) for k,s in groups.items()])

if __name__=='__main__':main()
