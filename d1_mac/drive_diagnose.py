"""Repeat #5180, its published neighborhood and the separate 0.580 m/s grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from .advance_diagnose import fixed_speed, measure
from .advance_trace import collect, plot_records
from .balance_diagnose import grid
from .d435_run import digest
from .drive_audit import BASELINE, PROBE
from .mixed_eval import write_csv
from .split_plot import NEW, OLD

MODES = [('before', '上轮均衡', OLD), ('after', '本轮驱动', NEW)]


def exact580():
    """Match the 0.590 m/s test's three P1 policies and 17 distances exactly."""
    for band, seed, _, x in fixed_speed():
        yield band, seed, .580, x


def summarize(rows):
    result = {}
    for mode, _, _ in MODES:
        group = [r for r in rows if r['mode']==mode]
        complete = [r for r in group if r['actual'] is not None]
        result[mode] = dict(trials=len(group), active=sum(r['active'] for r in group),
                            park=sum(r['park'] for r in group),
                            hit=sum(r['hit'] for r in group),
                            within_5pct=sum(r['active'] and .95 <= r['actual']/r['speed'] <= 1.05
                                            for r in complete),
                            completed_windows=len(complete),
                            mean_abs_bias_pct=(sum(abs(r['bias']) for r in complete)/len(complete)
                                               if complete else None),
                            max_abs_bias_pct=max((abs(r['bias']) for r in complete), default=None),
                            missed=[r['index'] for r in group if not r['hit']])
    return result


def check_previous(rows):
    """Both arms are simulated again. Check all previous-policy rows against storage."""
    with (BASELINE.parent/'near5180.csv').open(newline='') as f:
        archive = [r for r in csv.DictReader(f) if r['mode']=='after']
    current = [r for r in rows if r['mode']=='before']
    if len(current) != len(archive):
        raise ValueError('Missing historical approaches')
    for r, saved in zip(current, archive):
        for key, value in r.items():
            if key!='mode' and ('' if value is None else str(value)) != saved[key]:
                raise ValueError(f"Changed #5180 measurement for trial {r['index']} field {key}")


def trace(out, weights, rows):
    spec = next(grid())
    data = {}
    for path, mode in ((BASELINE, 'before'), (weights, 'after')):
        reference, = [r for r in rows if r['mode']==mode and r['index']==0]
        data[mode] = collect(path, mode, spec, reference)
    plot_records(out, data, PROBE, 4350, 5400, 150, MODES)


def diagnose(out, weights, jobs):
    out.mkdir(exist_ok=True, parents=True)
    arms = ((BASELINE, 'before'), (weights, 'after'))
    report = dict(case=PROBE, before_sha256=digest(BASELINE), after_sha256=digest(weights))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, specs in (('near5180', grid()), ('exact580', exact580())):
            tasks = [(path, mode, i, spec) for i, spec in enumerate(specs) for path, mode in arms]
            rows = list(pool.map(measure, tasks))
            if name == 'near5180':
                check_previous(rows)
                near = rows
                report['original'] = {r['mode']:r for r in rows if r['index']==0}
            report[name] = summarize(rows)
            print(name, report[name], flush=True)
            write_csv(out/f'{name}.csv', rows)
    trace(out, weights, near)
    if any(digest(p)!=report[m+'_sha256'] for p,m in arms):
        raise ValueError('Weights changed while measuring the diagnostic')
    (out/'diagnose5180.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    diagnose(args.out, args.weights, args.jobs)
