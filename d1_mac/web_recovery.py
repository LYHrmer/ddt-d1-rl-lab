"""Train and verify sparse-camera mixed-route residuals in MuJoCo WASM.

Run from the repository root after building the static site. Keep generated
trial weights outside the published directory until evaluating a fresh build.

  python -m d1_mac.web_recovery train --site .mac-cache/site
  python -m d1_mac.web_recovery evaluate --site .mac-cache/site

The training pool is #28701–28716. The evaluation includes the same pool,
the separate #28831–28846 stress set and the default geometry, at 5–8 cm.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE/'results/recovery'
PRIOR = tuple(range(28701, 28717))
STRESS = tuple(range(28831, 28847))
KEYS = ('front_entry', 'front_follow', 'rear_entry', 'rear_follow', 'front_gain', 'rear_gain',
        'pitch_hip', 'pitch_knee', 'wheel_bias', 'load_transfer', 'speed_feedback', 'gap')
HEADING = dict(heading=280, damping=5, steer_limit=6, deadband=.005)
VERSION = 'D1-recovery-web-v1'


def dump(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def layouts(file):
    from .fusion_world import course
    tracks = {}
    for i in (0, *PRIOR, *STRESS):
        for h in range(5, 9):
            w = course(i, rise=h/100)
            tracks[f'{i}-{h}'] = dict(seed=i, profile=w.profile, boxes=w.boxes)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(tracks, separators=(',', ':'), allow_nan=False)+'\n')


@contextmanager
def worker(site, source):
    with subprocess.Popen(['node', str(HERE/'test_drive_recovery.mjs'), str(site), str(source)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def query(ids, policy=None):
            proc.stdin.write(json.dumps(dict(ids=ids, policy=policy), allow_nan=False)+'\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f'WASM worker exited ({proc.poll()})')
            return json.loads(line)
        try:
            yield query
        finally:
            proc.stdin.close()


def fit_height(site, source, cm, native_alignment):
    rng = np.random.default_rng(143+cm)
    fixed = (28704, 28709, 28705, 28710, 28715)
    others = (28701, 28703, 28708, 28713, 28702, 28711, 28716)
    scale = np.array([.005, .008, .005, .008, .058, .064, .021, .013, .30, .36, .43, .005])
    center = np.array([0, -.004, -.003, -.002, -.085, 0., 0., 0., .10, 0., .20, 0.])
    bound = np.array([.02, .025, .025, .025, .20, .2, .10, .08, 1.5, 1.5, 2., .015])
    trials, validation = [], []

    with worker(site, source) as query:
        def rollout(vector, seeds, alignment):
            weights = dict(zip(KEYS, vector.tolist(), strict=True))
            # Score each endpoint separately. Publish both together only after selection.
            policy = dict(version=VERSION, alignment=alignment, transfer=[weights, weights])
            rows = query([f'{i}-{cm}' for i in seeds], policy)
            score = sum(15*r['ok']+6*(r['ok'] and r['active']==4)+2*r['active']
                        +max(-1, min(r['min'], .45))+sum(min(a, 50) for a in r['air'])/300
                        for r in rows)/len(rows)
            return dict(vector=vector.tolist(), score=score, passed=sum(r['ok'] for r in rows),
                        active=sum(r['ok'] and r['active']==4 for r in rows))

        for generation in range(4):
            candidates = [center]+[center+scale*rng.normal(size=len(center)) for _ in range(11)]
            if generation == 0:
                candidates[0] = np.zeros(len(center))
            batch = [*fixed, *rng.choice(others, size=2, replace=False).tolist()]
            for vector in candidates:
                trial = rollout(np.round(np.clip(vector, -bound, bound), 6), batch, HEADING)
                trials.append(dict(generation=generation, seeds=batch, **trial))
            elite = np.array([r['vector'] for r in
                              sorted(trials[-12:], key=lambda r: -r['score'])[:4]])
            center = .8*elite.mean(axis=0)+.2*center
            scale = .6*elite.std(axis=0)+.33*scale

        for trial in sorted(trials, key=lambda r: -r['score'])[:6]:
            for alignment in (native_alignment, HEADING):
                row = rollout(np.array(trial['vector']), (*PRIOR, 0), alignment)
                validation.append(dict(alignment=alignment, **row))
    return dict(cm=cm, trials=trials, validation=validation)


def select(fits, folder):
    # A single IMU response for both optical height bands. Prioritize finishes,
    # then full active lifts, then the continuous speed and support score.
    def rank(row):
        return (row['passed'], row['active'], row['score'])
    options = []
    for alignment in [r['alignment'] for r in fits[0]['validation'][:2]]:
        best = [max((r for r in f['validation'] if r['alignment']==alignment), key=rank)
                for f in fits]
        options.append((tuple(map(sum, zip(*(rank(r) for r in best), strict=True))), best))
    _, selected = max(options, key=lambda pair: pair[0])
    policy = dict(version=VERSION, alignment=selected[0]['alignment'],
                  transfer=[dict(zip(KEYS, r['vector'], strict=True)) for r in selected])
    dump(folder/'web-policy.json', policy)
    dump(folder/'web-fit.json', dict(version=VERSION, order=KEYS, seed_rule='143 + height_cm',
                                    selection_seeds=(*PRIOR, 0), selected=selected, fit=fits))
    return policy


def summary(rows):
    passed = [r for r in rows if r['passed']]
    return dict(trials=len(rows), passed=len(passed),
                active_pass=sum(r['active']==4 for r in passed),
                loaded_pass=sum(r['loaded']==4 for r in passed),
                collisions=sum(r['terminal']=='collision' for r in rows),
                falls=sum(r['terminal']=='fallen' for r in rows),
                timeouts=sum(r['terminal']=='timeout' for r in rows),
                mean_time_s=mean(r['time'] for r in passed) if passed else None,
                mean_abs_yaw_deg=mean(abs(r['approachYawDeg']) for r in rows
                                      if r['approachYawDeg'] is not None),
                mean_peak_mps=mean(r['peakMps'] for r in rows))


def aggregate(pairs, site, source, folder):
    config = json.loads((site/'controller.json').read_text())
    index = {row['id']: row for row in pairs}
    cases = {}
    for name, pool in [('prior', PRIOR), ('stress', STRESS)]:
        for cm in range(5, 9):
            group = [index[f'{i}-{cm}'] for i in pool]
            stats = {key: summary([r[key] for r in group]) for key in ('before', 'after')}
            cases[f'{name}_{10*cm}'] = dict(summary=stats, episodes=group)
    demos = {}
    tracks = json.loads(source.read_text())
    for route, key in [('fusion', '0-5'), ('fusion_70', '28831-7'), ('fusion_80', '28704-8')]:
        spec = next(c for c in config['courses'] if c['id']==route)
        assert all(spec[k]==tracks[key][k] for k in ['profile', 'boxes'])
        demos[route] = index[key]
        assert demos[route]['after']['passed'], key
    for key, row in index.items():
        if key.endswith(('-5', '-6')):
            assert row['before']==row['after'], key
    dump(folder/'web.json', dict(policy=config['recovery'],
                                input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                requested_mps=2.2, goal_m=16.35, timeout_s=45,
                                demos=demos, cases=cases))
    return {key: value['summary'] for key, value in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('layouts', 'train', 'evaluate'))
    parser.add_argument('--site', type=Path, default=Path('.mac-cache/site'))
    parser.add_argument('--source', type=Path, default=RESULTS/'web-input.json')
    parser.add_argument('--folder', type=Path, default=Path('.mac-cache/web-recovery'))
    parser.add_argument('--jobs', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.mode=='layouts':
        layouts(args.folder/'web-input.json')
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.mode=='train':
            alignment = json.loads((RESULTS/'policy.json').read_text())['alignment']
            fits = list(pool.map(lambda h: fit_height(args.site, args.source, h, alignment), (7, 8)))
            print(select(fits, args.folder))
        else:
            def pairs(cm):
                with worker(args.site, args.source) as query:
                    return [query([f'{i}-{h}'])[0] for h in (cm, cm-2) for i in (*PRIOR, *STRESS, 0)]
            rows = [r for group in pool.map(pairs, (7, 8)) for r in group]
            print(aggregate(rows, args.site, args.source, args.folder))


if __name__=='__main__':
    main()
