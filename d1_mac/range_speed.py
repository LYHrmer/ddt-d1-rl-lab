"""Paired WASM approach speeds at #52101, including held-out midpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import web_range
from .range_audit import OFFSET, SPEEDS, SPEED_ARCHIVE


def sweep(site, out, jobs):
    start = perf_counter()
    frozen = web_range.checks(site)
    route = web_range.scene('quad_cross', 52101)
    previous = {pair['new']['speed']: pair['new']
                for pair in json.loads(SPEED_ARCHIVE.read_bytes())['web']}

    def trial(speed):
        pair, = web_range.simulate(site, [route], speed, ['old', 'new'])
        if speed in previous and previous[speed] != pair['old']:
            raise ValueError(('Changed Support trace', speed))
        if pair['new'] != pair['old']:
            raise ValueError(('Unexpected constant-speed correction', speed))
        return pair

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        result = dict(approach=list(pool.map(trial, SPEEDS)), offset=list(pool.map(trial, OFFSET)))
    for name, rows in result.items():
        print(name, sum(pair['new']['stable'] for pair in rows), '/', len(rows), flush=True)
    if web_range.checks(site) != frozen:
        raise ValueError('Controller changed during sweep')
    out.parent.mkdir(parents=True, exist_ok=True)
    result.update(**frozen, jobs=jobs, elapsed_s=perf_counter()-start)
    out.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    sweep(args.site, args.out, args.jobs)
