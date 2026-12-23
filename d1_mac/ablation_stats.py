"""Pair D1 ablations by training seed and test approach.

Each bootstrap draw keeps the complete block of seeds and policies for a test
case. Intervals describe test-case variation conditional on the trained models.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ('full', 'no_feedback', 'no_residual', 'old_reward', 'no_hard', 'no_curriculum', 'no_dev')
GROUPS = ('all', 'fast', 'standard')
FLAGS = ('complete', 'park_pass', 'active_pass', 'four_active', 'traverse_within_10pct',
         'active_traverse_within_10pct', 'all_free')
HIGHER = FLAGS + ('steps_active',)
LOWER = ('traverse_rmse_mps', 'traverse_abs_error_mps', 'total_impulse_ns',
         'front_impulse_ns', 'rear_impulse_ns', 'rear2_impulse_ns', 'rear3_impulse_ns',
         'max_pitch_deg')
CONTRASTS = HIGHER + LOWER
# Speed and peak height are descriptive. Faster or higher need not be better.
FIELDS = CONTRASTS + ('traverse_mps', 'traverse_s', 'rear2_pre_mm', 'rear3_pre_mm',
                      'rear2_margin_mm', 'rear3_margin_mm')
BOOT_SEED = 143997
DRAWS = 4000


def observation(row):
    """Keep outcomes on all starts. Mask physical metrics on unfinished runs."""
    complete, park, active = (int(row[k]) for k in FLAGS[:3])
    steps = int(row['steps_active'])
    if not 0 <= active <= park <= complete <= 1 or not 0 <= steps <= 4 or (active and steps != 4):
        raise ValueError('Inconsistent D1 completion, parking, or active-lift flags')
    cmd = float(row['speed'])
    if not np.isfinite(cmd) or cmd <= 0:
        raise ValueError('Expected a positive finite speed command')
    measures = {}
    for k in FIELDS[len(HIGHER):]:
        if k == 'traverse_abs_error_mps':
            continue
        v = row[k]
        value = np.nan if v in ('', None) else float(v)
        if v not in ('', None) and not np.isfinite(value):
            raise ValueError(f'Non-finite {k}')
        measures[k] = value if complete else np.nan
    speed = measures['traverse_mps']
    measures['traverse_abs_error_mps'] = abs(speed-cmd)
    within = int(.9 <= speed/cmd <= 1.1)
    flags = [complete, park, active, int(steps == 4), within, active*within,
             complete*int(row['all_free'])]
    return np.array([*flags, steps, *(measures[k] for k in FIELDS[len(HIGHER):])], float)


def paired_grid(rows):
    """Require a rectangular case × seed × arm table and identical approaches."""
    records, cases, seeds = {}, {}, set()
    for row in rows:
        i, seed, arm = int(row['case']), int(row['train_seed']), row['arm']
        settings = (row['split'], int(row['seed']), float(row['speed']), float(row['start']))
        if settings[0] != ('fast' if settings[2] >= .75 else 'standard'):
            raise ValueError(f'Invalid speed stratum for case {i}')
        if cases.setdefault(i, settings) != settings:
            raise ValueError(f'Unmatched conditions for case {i}')
        key = i, seed, arm
        if key in records or arm not in ARMS:
            raise ValueError(f'Duplicate or unknown policy in {key}')
        records[key] = observation(row)
        seeds.add(seed)
    if len(set(cases.values())) != len(cases):
        raise ValueError('Repeated physical approach under multiple case IDs')
    if not cases or len(records) != len(seeds)*len(cases)*len(ARMS):
        raise ValueError('Expected all arms and training seeds for each case')
    ids, seeds = sorted(cases), sorted(seeds)
    grid = np.array([[[records[i, s, a] for a in ARMS] for s in seeds] for i in ids])
    strata = [cases[i][:2] for i in ids]
    return grid, strata, seeds


def case_weights(rng, strata, draws):
    # Within each speed group and P1 actor, resample physical approaches with
    # replacement. Use the same multiplicities for all arms and training seeds.
    blocks = defaultdict(list)
    for i, label in enumerate(strata):
        blocks[label].append(i)
    weights = np.zeros((draws, len(strata)))
    for block in blocks.values():
        n = len(block)
        weights[:, block] = rng.multinomial(n, np.full(n, 1./n), size=draws)
    return weights


def describe(values):
    result = dict(n=int(values.shape[0]*values.shape[1]))
    for i, field in enumerate(FIELDS):
        v = values[:, :, i]
        if field in FLAGS:
            result[field] = int(v.sum())
        else:
            valid = v[np.isfinite(v)]
            result[field] = dict(n=valid.size, missing=v.size-valid.size,
                                 mean=float(valid.mean()) if valid.size else None,
                                 median=float(np.median(valid)) if valid.size else None)
    return result


def compare(full, other, weights):
    """Report pairwise mean changes. Positive always favors the full arm."""
    k = len(CONTRASTS)
    left, right = full[:, :, :k], other[:, :, :k]
    delta = left-right
    delta[:, :, len(HIGHER):] *= -1.
    valid = np.isfinite(delta)
    # Collapse training seeds *inside* each case before weighting. A draw with
    # no paired measurements for a metric cannot contribute a zero effect.
    numerator = np.einsum('bc,cm->bm', weights, np.nansum(delta, axis=1))
    denominator = np.einsum('bc,cm->bm', weights, valid.sum(axis=1))
    result = {}
    for i, key in enumerate(CONTRASTS):
        mask = valid[:, :, i]
        n = int(mask.sum())
        x = delta[:, :, i][mask]
        draws = denominator[:, i] > 0
        boots = numerator[draws, i]/denominator[draws, i]
        low, high = np.percentile(boots, [2.5, 97.5]).tolist() if boots.size else (None, None)
        result[key] = dict(n=n, missing=mask.size-n, valid_cases=int(mask.any(axis=1).sum()),
                           full_mean=float(left[:, :, i][mask].mean()) if n else None,
                           other_mean=float(right[:, :, i][mask].mean()) if n else None,
                           effect=float(x.mean()) if n else None, ci_low=low, ci_high=high,
                           valid_draws=int(boots.size), full_wins=int((x>0).sum()),
                           ties=int((x==0).sum()), other_wins=int((x<0).sum()))
    return result


def group(grid, weights):
    return dict(cases=len(grid), pairs_per_arm=grid.shape[0]*grid.shape[1],
                common_complete=int(grid[:, :, :, 0].all(axis=2).sum()),
                arms={arm: describe(grid[:, :, i]) for i, arm in enumerate(ARMS)},
                contrasts={arm: compare(grid[:, :, 0],grid[:, :, i],weights)
                           for i, arm in enumerate(ARMS) if arm != 'full'})


def summarize(rows, draws=DRAWS):
    data, strata, seeds = paired_grid(rows)
    rng = np.random.default_rng(BOOT_SEED)
    result = dict(train_seeds=seeds, arms=ARMS, cases=len(data),
                  bootstrap=dict(seed=BOOT_SEED, draws=draws, unit='test case', strata=['split','seed'],
                                 interval='95% percentile conditional on the trained controllers'),
                  effect=dict(positive='favors full', full_minus_other=HIGHER, other_minus_full=LOWER,
                              proportions=FLAGS, measured_only_on_paired_completions=LOWER))
    for label in GROUPS:
        ids = [i for i, s in enumerate(strata) if label == 'all' or s[0] == label]
        if not ids:
            continue
        weights = case_weights(rng, [strata[i] for i in ids], draws)
        subset = data[ids]
        result[label] = group(subset,weights)
        result[label]['by_seed'] = {str(s):group(subset[:, j:j+1],weights)
                                    for j,s in enumerate(seeds)}
    return result


def write_summary(out):
    source = out/'episodes.csv'
    with source.open(newline='') as f:
        results = summarize(csv.DictReader(f))
    results['episodes_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    lines = []
    for split in GROUPS:
        if split not in results:
            continue
        block = results[split]
        for seed, data in [('all',block), *block['by_seed'].items()]:
            for arm, metrics in data['contrasts'].items():
                for metric, stats in metrics.items():
                    lines.append(dict(split=split,train_seed=seed,arm=arm,metric=metric,**stats))
    with (out/'contrasts.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(lines)
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    write_summary(args.out)
