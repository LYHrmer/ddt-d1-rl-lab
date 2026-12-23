"""Rerun the complete released fit and calibration for a timed comparison."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from . import confidence_train, confidence_select
from .d435_run import digest
from .efficient_reference import ROOT


def benchmark(root,jobs):
    out = root/'legacy-fit'
    start = perf_counter()
    confidence_train.train(out,jobs)
    trained = perf_counter()
    confidence_select.calibrate(out,jobs)
    elapsed = perf_counter()-start
    fit = json.loads((out/'selection.json').read_text())
    checks = {name:digest(out/name)==digest(ROOT/'fit'/name)
              for name in ('training.csv','development.csv','calibration.csv','final.npz')}
    n = fit['dev_cases']*len(fit['ranks'])+len(confidence_select.IDS)*len(confidence_select.FACTORS)
    report = dict(jobs=jobs,fit_s=elapsed,training_s=fit['training_s'],training_n=fit['episodes'],
                  selection_s=elapsed-fit['training_s'],calibration_s=elapsed-(trained-start),
                  dev_n=n,archive_equal=checks,sha256=digest(out/'final.npz'))
    (root/'refit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    benchmark(args.root,args.jobs)
