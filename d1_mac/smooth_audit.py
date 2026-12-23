"""D1 paired passage, pitch, velocity variation and wheel-centre clearance audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import pace_audit as pace, split_audit as split
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode

ROOT = Path(__file__).parent/'results/split'
BASELINE = ROOT/'guard/split.npz'
SEED = 251206
BANDS = split.BANDS
REAR = ('upward_impulse_ns', 'impulse_ns', 'precontact_ms')
MEASURES = ('speed_std_mps', 'speed_span_mps', 'min_edge_mm', 'rear23_min_edge_mm',
            *(f'rear23_{k}' for k in REAR),
            *(f'{a}{n}_edge_mm' for a in pace.AXLES for n in range(1, 5)
              if a != 'rear' or n not in (2, 3)),
            *(f'{a}{n}_command_air_ms' for a in pace.AXLES for n in range(1, 5)))
FLAGS = ('peak_overspeed', 'rear23_free', 'rear23_positive_edge')
JOINT = ('active_within_lower_pitch_std', 'active_within_lower_rear23_upward',
         'active_within_higher_rear23_edge', 'active_within_rear23_both_improved')


def cases(regression=False):
    """Independent command and distance strata for each P1 controller."""
    if regression:
        for previous, source in ((False, 'prior360'), (True, 'prior902')):
            for i, spec in split.cases(previous):
                yield i, (source, *spec[1:])
        return
    rng = np.random.default_rng(SEED)
    i, n = 4174, 40
    for label, lo, hi in BANDS:
        for seed in (41, 42, 43):
            speeds = lo+(hi-lo)*(np.arange(n)+rng.random(n))/n
            starts = .35-.70*(rng.permutation(n)+rng.random(n))/n
            for v, x in zip(speeds, starts):
                yield i, (label, float(v), 0., seed, float(x))
                i += 1


def speed_std(row):
    """Time-weighted population SD, including fractional first and last 2 ms samples."""
    v, rmse = row['traverse_mps'], row['traverse_rmse_mps']
    if v is None or rmse is None:
        return None
    return math.sqrt(max(0., rmse**2-(v-row['speed'])**2))


def annotate(row, steps):
    split.annotate(row, steps)
    row['speed_std_mps'] = speed_std(row)
    lo, hi = row['traverse_min_mps'], row['traverse_max_mps']
    row['speed_span_mps'] = None if lo is None or hi is None else hi-lo
    row['peak_overspeed'] = int(hi is not None and hi > 1.1*row['speed'])
    edges = []
    for s in steps:
        for a in pace.AXLES:
            edge = s[a+'_edge_mm']
            edges.append(edge)
            key = f"{a}{s['step']}_"
            row[key+'edge_mm'] = edge
            row[key+'command_air_ms'] = s[a+'_command_air_ms'] if edge is not None else None
    row['min_edge_mm'] = min(edges) if None not in edges else None
    rear = [row[f'rear{n}_edge_mm'] for n in (2, 3)]
    row['rear23_min_edge_mm'] = min(rear) if None not in rear else None
    row['rear23_positive_edge'] = int(None not in rear and min(rear) > 0.)
    row['rear23_free'] = row['rear2_free']*row['rear3_free']
    for k in REAR:
        values = [row[f'rear{n}_{k}'] for n in (2, 3)]
        row['rear23_'+k] = sum(values) if None not in values else None


def differences(pair):
    split.differences(pair)
    for key in MEASURES:
        a, b = pair['before_'+key], pair['after_'+key]
        pair['delta_'+key] = None if a is None or b is None else b-a
    ok = pair['after_active_traverse_within_10pct']

    def improves(keys, direction):
        values = [pair['delta_'+key] for key in keys]
        return int(ok and None not in values and all(direction*v > 0 for v in values))

    pair[JOINT[0]] = improves(('max_pitch_deg', 'speed_std_mps'), -1)
    pair[JOINT[1]] = improves(('rear2_upward_impulse_ns', 'rear3_upward_impulse_ns'), -1)
    pair[JOINT[2]] = improves(('rear2_edge_mm', 'rear3_edge_mm'), 1)
    pair[JOINT[3]] = pair[JOINT[1]]*pair[JOINT[2]]


def summarize(pairs):
    stats = split.summarize(pairs)
    for mode in ('before', 'after', 'delta'):
        for key in MEASURES:
            stats[mode][key] = distribution([p[mode+'_'+key] for p in pairs])
        if mode != 'delta':
            for key in FLAGS:
                stats[mode][key] = sum(p[mode+'_'+key] for p in pairs)
    for key in FLAGS:
        changes = [p['after_'+key]-p['before_'+key] for p in pairs]
        stats[key] = dict(gained=changes.count(1), lost=changes.count(-1))
    stats.update({key: sum(p[key] for p in pairs) for key in JOINT})
    return stats


def representative(pairs, band):
    """Closest to the two controllers' marginal medians, regardless of improvement."""
    values = {'low': ('max_pitch_deg', 'speed_std_mps'),
              'fast': ('rear2_upward_impulse_ns', 'rear3_upward_impulse_ns',
                       'rear2_edge_mm', 'rear3_edge_mm')}[band]
    keys = [m+'_'+k for m in ('before', 'after') for k in values]
    rows = [p for p in pairs if p['split']==band]
    eligible = [p for p in rows if p['both_active'] and all(p[k] is not None for k in keys)]
    if not eligible:
        return None
    q = [np.percentile([p[k] for p in rows if p[k] is not None], [25, 50, 75]) for k in keys]
    lo, center, hi = np.array(q).T
    scale = np.maximum(hi-lo, 1e-8)
    scores = (np.abs(np.array([[p[k] for k in keys] for p in eligible])-center)/scale).sum(axis=1)
    r = min(zip(scores,eligible), key=lambda x:(x[0],x[1]['case']))[1]
    return dict(case=r['case'], seed=r['seed'], speed=r['speed'], x=r['start'])


def metadata(i, spec):
    source, speed, offset, seed, x = spec
    if offset != 0.:
        raise ValueError('Expected the first riser at 2 m')
    band = 'low' if speed < .55 else ('mid' if speed < .75 else 'fast')
    return dict(case=i, source=source, split=band, speed=speed, distance_m=2.-x,
                offset=offset, start=x, seed=seed)


def measure(path, meta, mode):
    row, steps, _ = run_episode(path, meta['seed'], meta['speed'], meta['start'],
                                audit_type=split.SupportAudit)
    row.update(meta, mode=mode)
    annotate(row, steps)
    return row, [dict(**meta, mode=mode, **s) for s in steps]


def paired(job):
    i, spec, weights, archived = job
    meta = metadata(i, spec)
    before, first = archived or measure(BASELINE,meta,'before')
    after, second = measure(weights,meta,'after')
    pair = meta.copy()
    for row in (before, after):
        for key in (*pace.FLAGS, *pace.MEASURES, *split.FLAGS, *split.MEASURES, *FLAGS, *MEASURES):
            pair[row['mode']+'_'+key] = row[key]
    differences(pair)
    return pair, [before,after], first+second


def _records(path):
    """Parse the previous release's after arm in its original schema."""
    with path.open(newline='') as stream:
        for r in csv.DictReader(stream):
            if r['mode'] == 'after':
                yield {k:(v if k in ('split','source','mode','missed_steps') or k.endswith('_flex_times_ms')
                          else json.loads(v) if v else None) for k,v in r.items()}


def historical(suite):
    """Reuse full-resolution split scores only with the original weights and approach."""
    known = {i:metadata(i,s) for i,s in suite}
    archive, provenance = {}, []
    for folder, source in ((ROOT,'prior360'),(ROOT/'regression','prior902')):
        report = json.loads((folder/'summary.json').read_text())
        files = [folder/'episodes.csv',folder/'risers.csv']
        if (report['after_sha256'] != digest(BASELINE) or report['mujoco'] != mj.__version__
                or report['numpy'] != np.__version__):
            raise ValueError('Incompatible archived baseline, rerun with --rerun-baseline')
        info = dict(source=source, sha256={p.name:digest(p) for p in files}, checked=[])
        ids = []
        for r in _records(files[0]):
            i = r['case']
            if i in archive:
                raise ValueError(f'Duplicate archived approach {i}')
            archive[i] = (r, [])
            ids.append(i)
        for s in _records(files[1]):
            archive[s['case']][1].append(s)
        for i in ids:
            meta = known[i]
            row, steps = archive[i]
            for record in (row,*steps):
                record.update(source=source,mode='before')
                if any(record[k]!=v for k,v in meta.items()):
                    raise ValueError(f'Archived approach mismatch {i}')
            annotate(row, steps)
        # Re-run one approach per P1 and speed band per source. Compare every
        # trajectory summary and every per-riser measurement before reuse.
        for label, *_ in BANDS:
            for seed in (41,42,43):
                i = next(i for i in ids if known[i]['split']==label and known[i]['seed']==seed)
                if measure(BASELINE,known[i],'before') != archive[i]:
                    raise ValueError(f'Archived measurements changed for {i}, use --rerun-baseline')
                info['checked'].append(i)
        provenance.append(info)
    if set(archive)!=set(known):
        raise ValueError('Historical suite does not match the released baseline')
    return archive, provenance


def audit(out, weights, jobs, regression=False, rerun_baseline=False):
    out.mkdir(parents=True,exist_ok=True)
    suite = list(cases(regression))
    hashes = digest(BASELINE),digest(weights)
    archive, sources = historical(suite) if regression and not rerun_baseline else ({},[])
    pairs,episodes,risers = [],[],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((i,spec,weights,archive.get(i)) for i,spec in suite)
        for pair,rows,steps in pool.map(paired,tasks):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%40==0 or len(pairs)==len(suite):
                print(f'{len(pairs)}/{len(suite)} pairs',flush=True)
    if hashes != (digest(BASELINE),digest(weights)):
        raise RuntimeError('Policy changed during the paired evaluation')
    write_csv(out/'pairs.csv',pairs)
    write_csv(out/'episodes.csv',episodes)
    write_csv(out/'risers.csv',risers)
    with (out/'failures.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(episodes[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['active_pass'])
    stats = dict(scope='regression' if regression else 'fresh', before_sha256=hashes[0],
                 after_sha256=hashes[1], mujoco=mj.__version__, numpy=np.__version__,
                 archived_before=len(archive), archives=sources, bands=BANDS,
                 holdout_seed=None if regression else SEED)
    groups = {k:[p for p in pairs if p['split']==k] for k, *_ in BANDS}
    groups['all'] = pairs
    if regression:
        groups.update({k:[p for p in pairs if p['source']==k] for k in ('prior360','prior902')})
    else:
        demos = {k:representative(pairs,k) for k in ('low','fast')}
        (out/'cases.json').write_text(json.dumps(demos,indent=2,allow_nan=False)+'\n')
    for label, group in groups.items():
        s = stats[label] = summarize(group)
        print(label,len(group),'pairs',*(f"{key} {s['before'][key]} -> {s['after'][key]}"
              for key in ('active_pass','within','active_traverse_within_10pct')),flush=True)
    (out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    return stats


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--regression',action='store_true')
    p.add_argument('--rerun-baseline',action='store_true',
                   help='Recompute both controllers even for historical cases')
    args = p.parse_args()
    audit(args.out,args.weights,args.jobs,args.regression,args.rerun_baseline)
