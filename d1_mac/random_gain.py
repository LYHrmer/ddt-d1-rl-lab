"""Fit the intercept and speed slope of P1 rear-calf gain by cross-entropy search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .d435_run import digest
from .mixed import START, DT, episode
from .mixed_eval import write_csv
from .random_select import scene
from .timing import TimingDriver, scaled_actor
from .timing_train import margins, stair_case

SEED = 6161


def evaluate(job):
    weights, gain, slope, speed, x, seed = job
    driver = TimingDriver(seed, weights, d435=True)
    driver.lift.actor = scaled_actor(driver.lift.actor, gain, slope)
    row, steps, _ = episode(scene(0.), driver, speed, START+round(5./speed/DT), x)
    # Credit loading every step and parking. An early lift alone earns neither.
    support = sum(r['rear_loaded_ms'] is not None for r in steps)/4
    reward = (3*row['park_pass'] + 2*row['active_pass'] + support + min(margins(steps))
              - .03*max(0., row['max_pitch_deg']-12) - .5*(1-row['clean']))
    return reward, row['park_pass'], row['active_pass'], support


def fit(out, jobs, *, speed_fit=False):
    src = out/'timing-only.npz'
    with np.load(src, allow_pickle=False) as data:
        if 'rear_calf_gain' in data:
            raise ValueError('Expected timing-only weights')
        timing = dict(data)
    seed = SEED + int(speed_fit)
    rng = np.random.default_rng(seed)
    if speed_fit:
        report = json.loads((out/'gain.json').read_text())
        if digest(src) != report['timing_sha256']:
            raise ValueError('Gain and timing weights do not match')
        intercept = report['rear_calf_gain']
        mean, sigma = 0., .28
    else:
        mean, sigma = 1., .135
    log = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for generation in range(1, 5):
            # Common random numbers within each generation, fresh approaches across generations.
            cases = [(*stair_case(rng), 41+i%3) for i in range(15)]
            if speed_fit:
                # Include both speed limits, with fresh distances and all three P1 actors.
                cases.extend((v, float(rng.uniform(-.35,.35)), k)
                             for v in (.45,.80) for k in (41,42,43))
            population = rng.normal(mean, sigma, size=9)
            if not speed_fit:
                population = np.clip(population, .8, 1.25)
            params = [(intercept, v) if speed_fit else (v, 0.) for v in population]
            tasks = [(src, gain, slope, *case) for gain, slope in params for case in cases]
            results = np.array(list(pool.map(evaluate, tasks))).reshape(len(population),len(cases),4)
            scores = results[:,:,0].mean(axis=1)
            elite = np.argsort(-scores,kind='stable')[:3]
            mean = float(population[elite].mean())
            sigma = max(.008, float(population[elite].std()))
            for i, (gain, slope) in enumerate(params):
                row = dict(generation=generation, gain=gain)
                if speed_fit:
                    row['slope'] = slope
                row.update(reward=scores[i], parked=int(results[i,:,1].sum()),
                           active=int(results[i,:,2].sum()), mean_support=results[i,:,3].mean(),
                           elite=int(i in elite))
                log.append(row)
            print(generation, mean, sigma, scores[elite], flush=True)
    name = 'speed' if speed_fit else 'gain'
    write_csv(out/f'{name}_search.csv', log)
    dest = out/('timing.npz' if speed_fit else 'timing-constant.npz')
    gains = dict(rear_calf_gain=intercept, rear_calf_slope=mean) if speed_fit else dict(rear_calf_gain=mean)
    np.savez(dest, **timing, **gains)
    report = dict(seed=seed, generations=generation, candidates=len(population),
                  environments_per_candidate=len(cases), episodes=len(log)*len(cases),
                  timing_sha256=digest(src), sha256=digest(dest), **gains)
    (out/f'{name}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    a = p.parse_args()
    fit(a.out,a.jobs)
    fit(a.out,a.jobs,speed_fit=True)
