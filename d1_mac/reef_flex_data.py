"""Collect the on-policy alternative only. The wider branch is already recorded."""
from concurrent.futures import ProcessPoolExecutor
import json
from .reef_flex import ROOT,Flex
from .reef_data import generate
from .sail_trial import trial


def collect(row):
    r=trial(row,Flex(forced=True))
    return dict(scene=row,run=r)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for split in ('train','dev'):
            with (ROOT/(split+'.jsonl')).open('w') as f:
                for g in pool.map(collect,generate(split)):
                    print(json.dumps(g,separators=(',',':')),file=f,flush=True)
                    print(g['scene']['name'],g['run']['state'],flush=True)
