"""Fit a causal load model, then search for a six-action wheel-leg recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np

from . import grip_online as old
from .grip_load import ROOT, FIELDS, LIMIT, VERSION, Predictive, features
from .grip_train import run
from .test_grip_online import apply_road

SEED = 336191


def archive():
    groups = json.loads((old.ROOT/'evaluation.json').read_text())['results']
    return {c['index']: (c['index'], c['domain'], c['command'])
            for g in groups.values() for c in g['rows']}


def road(d):
    if 'mode' in d:
        return partial(apply_road, mode=d['mode'], high=d['mu'], low=d['low'], offset=d['offset'])


def collect(case):
    """Record only current features. Shift load targets separately inside each episode."""
    index, d, cmd = case
    inputs, valid, loads = [], [], []

    class Probe(old.Online):
        prev = None

        def step(self, body, speed, edges, delta, axle, force):
            dv = 0. if self.prev is None else speed-self.prev
            self.prev = speed
            out = super().step(body, speed, edges, delta, axle, force)
            inputs.append(features(body, speed, axle, force, delta, dv))
            valid.append(out is not delta)
            loads.append((sum(force[:2]), sum(force[2:])))
            return out

    run((d, cmd, old.load(), False), controller=Probe, road=road(d))
    active = np.array(valid[:-2], dtype=bool)
    force = np.array(loads)
    return (np.array(inputs[:-2])[active], .5*(force[1:-1]+force[2:])[active], force[:-2][active])


def fit(pool, cases):
    x, y, _ = map(np.concatenate, zip(*pool.map(collect, cases)))
    # Explicit tensor contractions avoid spurious Accelerate matmul warnings.
    gram = np.einsum('ij,ik->jk', x, x)
    rhs = np.einsum('ij,ik->jk', x, y)
    model = np.linalg.solve(gram+.4*np.eye(x.shape[1]), rhs)
    return model, len(x)


def trial(job):
    (i, d, cmd), weights = job
    return run((d, cmd, weights, True), controller=Predictive, road=road(d))


def score(pool, pop, predictor, cases):
    jobs = [(c, (w, predictor)) for w in pop for c in cases]
    rewards = np.array(list(pool.map(trial, jobs))).reshape(len(pop), -1)
    scores = 30*(rewards > 10).sum(1) + rewards.mean(1) + .3*rewards.min(1)
    return rewards, scores


def train(pool, out):
    start = time.monotonic()
    archive_cases = archive()
    fit_cases = list(archive_cases.values())[:30]
    predictor, n = fit(pool, fit_cases)
    # Replay transitions where the frozen forecast may request correction.
    checks = ['speed19', 'heldout_speed13', 'heldout_speed38', 'speed34', 'speed35',
              'heldout_speed29', 'heldout_speed31', 'fixed8', 'fixed16', 'fixed29',
              'fixed31', 'speed39', 'historical1', 'heldout_fixed11', 'heldout_fixed12']
    checks += [k for k in archive_cases if k.startswith(('smooth', 'patch'))]
    rng = np.random.default_rng(SEED)
    hard = archive_cases['speed19']
    nearby = [('neighbor'+str(j), dict(hard[1], mu=hard[1]['mu']+rng.uniform(-.018,.018)),
               hard[2]+rng.uniform(-.009,.009)) for j in range(6)]
    log = []
    mean, std = np.zeros_like(LIMIT), LIMIT*.65
    elite = []
    for g in range(6):
        if not g:
            pop = [mean]+list(rng.uniform(-1.,1.,(24,6))*LIMIT)
        else:
            pop = elite+[mean]+list(rng.normal(mean, std, (9,6)).clip(-LIMIT, LIMIT))
        batch = [hard, nearby[g], archive_cases[checks[1+g]], archive_cases[checks[7+g]]]
        reward, rank = score(pool, pop, predictor, batch)
        idx = np.argsort(-rank)
        elite = [pop[i] for i in idx[:2]]
        chosen = np.array([pop[i] for i in idx[:4]])
        mean = .2*mean+.8*chosen.mean(0)
        std = np.maximum(.05*LIMIT, .35*std+.65*chosen.std(0))
        log.append(dict(batch=[c[0] for c in batch],best=float(rank.max()),control=elite[0].tolist(),
                        episodes=reward.size,reward=reward[idx[0]].tolist()))
        print(g, log[-1], flush=True)
    finalists = np.unique([r['control'] for r in log], axis=0)
    batch = [archive_cases[k] for k in checks]+nearby
    reward, rank = score(pool, finalists, predictor, batch)
    best = finalists[np.argmax(rank)]
    out.mkdir(parents=True, exist_ok=True)
    policy = dict(version=VERSION, fields=FIELDS, predictor=predictor.tolist(), control=best.tolist())
    (out/'policy.json').write_text(json.dumps(policy, indent=2)+'\n')
    info = dict(seed=SEED, fit_cases=[c[0] for c in fit_cases], fit_frames=n, nearby=nearby,
                elapsed_s=time.monotonic()-start, history=log,
                selection=dict(cases=[c[0] for c in batch], control=finalists.tolist(),
                               rank=rank.tolist(), reward=reward.tolist(), episodes=reward.size))
    (out/'training.json').write_text(json.dumps(info, indent=2)+'\n')
    print('selected', best, 'ranks', rank, 'seconds', info['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        train(pool, args.out)
