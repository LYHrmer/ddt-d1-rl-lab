"""Seventh profile collected after rear-calf impingement on training branches."""
from .tack_data import ROOT,ACTIONS,generate,Tack,trial,json,ProcessPoolExecutor


def extra(r):
    return dict(scene=r,runs=[trial(r,Tack(forced=(side,6))) for side in (0,1)])


if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        for split in ('train','dev'):
            with (ROOT/('extra_'+split+'.jsonl')).open('x') as f:
                for d in pool.map(extra,generate(split)):
                    print(json.dumps(d,separators=(',',':')),file=f,flush=True)
                    print(d['scene']['name'],*[r['state'] for r in d['runs']],flush=True)
