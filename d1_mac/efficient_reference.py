"""Verified confidence-policy reference data. The evaluator must replay CHECKS before reuse."""
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import mujoco as mj
import numpy as np

from . import confidence_audit, confidence_holdout, robust_audit
from .atec_bridge import ATEC, PUBLISHED
from .d435_run import digest

ROOT = Path(__file__).parent/'results/confidence'
BASELINE = ROOT/'fit/final.npz'
HISTORY = (('prior_combined',6350), ('prior_combined',6300),
           ('old_combined',6083), ('old_combined',6082))
# Four speed strata, all P1 actors, a missed lift, both stalls, and the four old approaches.
CHECKS = (('clean',6556), ('clean',6620), ('sensor',6588), ('sensor',6636),
          ('depth',6559), ('terrain',6570), ('combined',6570), ('combined',6604), *HISTORY)

# Pin actual input bytes from release a5d1bac. Each group hashes ordered SHA-256 digests.
WEIGHT_SHA = '490ae659214049a045a7842a7c8e5c75ae6cfc62c8aa6445e85b683f94dd0f9b'
INPUT_SHA = '8f1b36c3d54c85f25141c87eae7f2e5e3c679f8c8b8c963c12fe45a4e9c08a59'
FILES = ('episodes.csv','risers.csv','progress.csv','summary.json')
TABLE_SHA = {'holdout':'334a9a7e82ddd423d66ec67680005226525294bfdfa23ee3b0f57fcaabc9b4f7',
             'audit':'02c9baec531f15c894107e663687838c1d370efc851223497f3ca02a758ced67'}
TEXT = {'mode','suite','split','scenario','missed_steps','front_flex_times_ms','rear_flex_times_ms'}


def cases():
    yield from confidence_holdout.cases()
    for name,i in HISTORY:
        yield confidence_audit.get_case(name,i)


def _hash_group(digests):
    return hashlib.sha256(b''.join(bytes.fromhex(h) for h in digests)).hexdigest()


def _input_digest():
    actors = [PUBLISHED/f'p1-{n}.npz' for n in (41,42,43)]
    tools = [ATEC/'task_a/tools'/f'd1g2_taska_{k}.py'
             for k in ('depth','lift','sequence','timing','edges')]
    return _hash_group(digest(p) for p in [*actors,PUBLISHED/'basic/basic.npz',*tools])


def _parse(value):
    if not value:
        return None
    return int(value) if value.isdecimal() else float(value)


def _load_table(payload,specs):
    """Only read the previous 'after' arm. Match the entire approach on all six records."""
    records = {key:([],[],[]) for key in specs}
    for part,name in enumerate(FILES[:3]):
        with io.TextIOWrapper(io.BytesIO(payload[name]),encoding='utf-8',newline='') as stream:
            for raw in csv.DictReader(stream):
                if raw['mode']!='after':
                    continue
                key = raw['suite'],int(raw['case'])
                if key not in specs:
                    continue
                row = {k:v if k in TEXT else _parse(v) for k,v in raw.items()}
                for k,v in specs[key].items():
                    if row[k]!=v:
                        raise ValueError(f'Approach mismatch in {name} {key} {k}')
                row['mode'] = 'before'
                records[key][part].append(row)
    cache = {}
    for key,(episode,steps,progress) in records.items():
        if (len(episode),len(steps),len(progress))!=(1,4,1):
            raise ValueError(f'Incomplete or duplicate records for {key}')
        robust_audit.validate_geometry(specs[key],steps)
        cache[key] = episode[0],steps,progress[0]
    return cache


def archives():
    """Return all 484 reference tuples or an empty cache for a full baseline rerun.

    Immutable archive checks and version pins identify potential hits. A live spot
    comparison in the evaluation pool also tests simulator and scoring changes.
    """
    info = dict(verified=0,compatible=False,sha256={},mujoco=mj.__version__,numpy=np.__version__,
                platform=platform.system(),machine=platform.machine(),python=platform.python_version())
    try:
        if (info['platform'],info['machine'],sys.version_info[:2])!=('Darwin','arm64',(3,12)):
            raise ValueError('Different platform, architecture or Python runtime')
        if digest(BASELINE)!=WEIGHT_SHA or _input_digest()!=INPUT_SHA:
            raise ValueError('Different confidence weights, P1 actors or ATEC inputs')
        info.update(baseline_sha256=WEIGHT_SHA,input_sha256=INPUT_SHA)
        cache = {}
        all_cases = list(cases())
        for group,expected in TABLE_SHA.items():
            payload = {name:(ROOT/group/name).read_bytes() for name in FILES}
            hashes = {name:hashlib.sha256(b).hexdigest() for name,b in payload.items()}
            info['sha256'][group] = hashes
            if _hash_group(hashes.values())!=expected:
                raise ValueError(f'Archive checksum mismatch in {group}')
            report = json.loads(payload['summary.json'])
            if (report['after_sha256']!=WEIGHT_SHA or report['mujoco']!=info['mujoco']
                    or report['numpy']!=info['numpy']):
                raise ValueError(f'Incompatible policy or numerical stack in {group}')
            specs = {(m['suite'],m['case']):m for m in all_cases
                     if (m['suite'] in confidence_holdout.SCENARIOS)==(group=='holdout')}
            cache.update(_load_table(payload,specs))
        if len(cache)!=484 or not set(CHECKS)<=cache.keys():
            raise ValueError('Incomplete reference set')
    except (OSError,ValueError,KeyError,csv.Error) as exc:
        info['reason'] = type(exc).__name__ if isinstance(exc,OSError) else str(exc)
        return {},info
    info.update(verified=len(cache),compatible=True)
    return cache,info
