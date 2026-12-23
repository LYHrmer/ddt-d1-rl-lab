"""Independent paired spot checks after freezing the final timing policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
from pathlib import Path
import numpy as np
from .timing_eval import run, summarize, paired, write_csv


def cases():
    rng = np.random.default_rng(6123)
    for kind in ('stairs','mixed'):
        for i in range(18):
            yield dict(split='fresh',kind=kind,layout=921+i,
                       offset=float(rng.uniform(-.245,.245)),
                       grade_deg=float(rng.uniform(3.5,4.5)) if kind=='mixed' else 0.,
                       seed=41+i%3,start=float(rng.uniform(-.12,.12)),
                       speed=float(rng.uniform(.45,.80)))


def evaluate(out,weights,jobs):
    out.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run,[(c,weights) for c in cases()]))
    assert digest==hashlib.sha256(weights.read_bytes()).hexdigest()
    rows = [r for batch,_ in results for r in batch]
    write_csv(out/'fresh_pairs.csv',paired(rows))
    write_csv(out/'fresh_risers.csv',[r for _,batch in results for r in batch])
    summary = summarize(rows)
    summary['weights_sha256'] = digest
    (out/'fresh_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    evaluate(args.out,args.weights,args.jobs)
