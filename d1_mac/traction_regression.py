"""Re-run the original 18 D1 scenes and compare against e93f09e."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from . import vector_audit, vector_obstacle, summit_audit
from .recovery_audit import save


ROOT = Path(__file__).parent/'results'
OUTPUT = ROOT/'traction/regression.json'
BASE = 'e93f09ec9bc961b505ce1497eda8332cb890dd47'
# Pin the four git blobs by their file SHA-256, also usable in shallow clones.
ARCHIVES = {
    'vector/audit/episodes.csv': '1d49abbf961c0c287461106b7bc5b0e8a88aa96a172a5d5a03963a936c2bbf7a',
    'vector/audit/audit.json': 'ec1bfc4e2ba6b91ec2d354574c026e520af2c5903c276ef986e0478d7cdeb14c',
    'summit/audit.json': '384c59b8b4f876b9ce1fa407f0814c391c2a77c611824306e2d418f163d36022',
    'vector/obstacles.json': '0442544bb94fe5cafc5c3f398fdee61549c778ee06c29389ae11fc0efede3126',
}


def archives():
    data = {}
    for name, fingerprint in ARCHIVES.items():
        blob = (ROOT/name).read_bytes()
        if sha256(blob).hexdigest() != fingerprint:
            raise ValueError(f'Expected {name} from git {BASE}')
        data[name] = blob
    return data


def collect(work, jobs):
    vector_audit.evaluate(work/'vector', jobs)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(vector_obstacle.run, [0, *vector_obstacle.HOLDOUT]))
    save(work/'slalom.json', dict(rows=rows, elapsed_s=perf_counter()-started))
    print('slalom', len(rows), flush=True)
    save(work/'summit.json', summit_audit.collect(True, jobs))


def vector_summary(ref, work):
    source = ref['vector/audit/episodes.csv']
    actual = (work/'vector/episodes.csv').read_bytes()
    rows = list(csv.DictReader(io.StringIO(actual.decode())))
    old = json.loads(ref['vector/audit/audit.json'])
    data = json.loads((work/'vector/audit.json').read_text())
    changed = sorted(k for k in old.keys() | data.keys() if old.get(k) != data.get(k))
    commands = dict(trials=data['trials'], rows=len(rows), seed=data['seed'],
                    episodes_byte_identical=source==actual,
                    episodes_sha256=sha256(actual).hexdigest(), changed_report_keys=changed,
                    velocity_sha256=data['velocity_sha256'], terrain_sha256=data['terrain_sha256'],
                    straight=[{k:r[k] for k in ('requested_mps','cruise_mps','max_mps','brake_m')}
                              for r in data['straight'] if r['requested_mps']==2.2],
                    elapsed_s=round(data['elapsed_s'], 3))
    for arm in ('learned','manual'):
        subset = [r for r in rows if r['mode']==arm]
        commands[arm] = dict(trials=len(subset),
                             completed=sum(r['completed']=='True' for r in subset),
                             stopped=sum(r['stopped']=='True' for r in subset))
    terrain = data['regression']
    identical = sum(a==b for a,b in zip(old['regression'], terrain, strict=True))
    by_route = {}
    for route in dict.fromkeys(r['name'] for r in terrain):
        group = [r for r in terrain if r['name']==route]
        by_route[route] = dict(trials=len(group), passed=sum(r['learned']['passed'] for r in group))
    return commands, dict(trials=len(terrain), manual_learned_identical=data['identical'],
                          matching_archived=identical, passed=sum(r['learned']['passed'] for r in terrain),
                          failures=[[r['name'], r['v']] for r in terrain if not r['learned']['passed']],
                          by_route=by_route)


def slalom_summary(ref, work):
    old = json.loads(ref['vector/obstacles.json'])
    original = [p['learned'] for p in (old['demo'], *old['holdout'])]
    run = json.loads((work/'slalom.json').read_text())
    rows = run['rows']
    matched = sum(a==b for a,b in zip(original, rows, strict=True))
    return dict(arm='learned', trials=len(rows), passed=sum(r['passed'] for r in rows),
                matching_archived=matched, holdout_passed=sum(r['passed'] for r in rows[1:]),
                min_gap_mm=min(g for r in rows for g in r['min_gap_mm'] if g is not None),
                elapsed_s=round(run['elapsed_s'], 3))


def _digest(records):
    return sha256(json.dumps(records, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()


def summit_summary(ref, work):
    batch = json.loads((work/'summit.json').read_text())
    summit_audit.validate(batch, True)
    past = json.loads(ref['summit/audit.json'])
    if any(past[k]!=v for k,v in batch['policy'].items()):
        raise ValueError('Controller weights changed since the archived evaluation')
    originals, reruns, deltas = [], [], []
    for group, tasks in summit_audit.groups():
        for task, pair in zip(tasks, past['cases'][group]['episodes'], strict=True):
            a = pair['new']
            row = batch['rows'][len(reruns)]
            b = summit_audit.rounded(summit_audit.compact_pair(dict(new=row)))['new']
            originals.append(a)
            reruns.append(b)
            if a!=b:
                fields = sorted(k for k in a.keys() | b.keys() if a.get(k)!=b.get(k))
                deltas.append(dict(group=group, seed=task[1], changes=fields))
    return dict(trials=len(reruns), passed=sum(r['passed'] for r in reruns),
                active_pass=sum(r['active_pass'] for r in reruns),
                supported_pass=sum(r['supported_pass'] for r in reruns),
                matching_archived=len(reruns)-len(deltas), changed=deltas,
                mean_cruise_mps=round(mean(r['cruise_mps'] for r in reruns), 6),
                min_gap_mm=min(g for r in reruns for g in r['min_gap_mm'] if g is not None),
                elapsed_s=round(batch['elapsed_s'], 3), weights=batch['policy'],
                archived_episodes_sha256=_digest(originals), rerun_episodes_sha256=_digest(reruns),
                comparison='Every archived episode field at the original six-decimal precision')


def summarize(ref, work, jobs):
    commands, terrain = vector_summary(ref, work)
    slalom = slalom_summary(ref, work)
    summit = summit_summary(ref, work)
    matched = (commands['episodes_byte_identical'] and
               not set(commands['changed_report_keys'])-{'elapsed_s'} and
               terrain['matching_archived']==151 and slalom['matching_archived']==17 and
               summit['matching_archived']==251)
    return dict(baseline_commit=BASE, archived_sha256=ARCHIVES, jobs=jobs,
                commands=commands, terrain=terrain, summit=summit, slalom=slalom,
                all_matched=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=range(1,9), default=2)
    parser.add_argument('--work', type=Path, help='Keep raw outputs in a new directory')
    args = parser.parse_args()
    ref = archives()
    with TemporaryDirectory() as tmp:
        work = args.work or Path(tmp)
        if args.work:
            work.mkdir(parents=True, exist_ok=False)
        collect(work, args.jobs)
        result = summarize(ref, work, args.jobs)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    print(OUTPUT)
    if not result['all_matched']:
        raise SystemExit('A regression was detected')


if __name__=='__main__':
    main()
