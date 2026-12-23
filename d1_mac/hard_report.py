"""Audit pairing and summarize all approaches including stalls and missed active lifts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .confidence_audit import HIT
from .hard_audit import groups, key

STRICT = 'active_traverse_within_5pct'


def summarize(rows):
    def eligible(r):
        return int(r[HIT])
    shared = [(a,b) for a,b in rows if eligible(a) and eligible(b)]
    summary = dict(trials=len(rows),shared=len(shared))
    for j,mode in enumerate(('before','after')):
        arm = [pair[j] for pair in rows]
        active = [r for r in arm if int(r['active_pass'])]
        stats = summary[mode] = {k:sum(int(r[k]) for r in arm)
                                 for k in ('active_pass',HIT,STRICT,'stalled','rear23_free')}
        stats['third_not_crossed'] = sum(r['uncrossed_step']=='3' for r in arm)
        stats['active_abs_bias_pct'] = mean(float(r['abs_bias_pct']) for r in active) if active else None
        for metric in ('abs_bias_pct','rear2_edge_mm','rear3_edge_mm'):
            values = [float(p[j][metric]) for p in shared if p[j][metric]]
            stats[metric] = dict(valid=len(values),mean=mean(values) if values else None,
                                 minimum=min(values) if values else None)
    for k,sign in [('lost',-1),('recovered',1)]:
        summary[k] = [[a['suite'],int(a['case'])] for a,b in rows if eligible(b)-eligible(a)==sign]
    return summary


def report(root):
    data = json.loads((root/'audit.json').read_text())
    paired = {}
    for name,specs in groups().items():
        with (root/name/'episodes.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=len(specs)*2 or data['counts'][name]!=len(specs):
            raise ValueError('Missing episodes for '+name)
        batch = paired[name] = []
        for m,a,b in zip(specs,rows[::2],rows[1::2],strict=True):
            for r,label in ((a,'before'),(b,'after')):
                if ((r['suite'],int(r['case']))!=key(m) or r['mode']!=label or
                    any(float(r[k])!=m[k] for k in ('speed','seed','start','noise_seed','sensor_seed'))):
                    raise ValueError('Approach mismatch in '+name)
            batch.append((a,b))
    standard = [p for k in ('common','prior','fresh','confirm') for p in paired[k]
                if p[0]['suite']=='clean']
    sets = dict(paired,standard=standard,fast_standard=[p for p in standard if p[0]['split']=='fast'])
    scores = {k:summarize(rows) for k,rows in sets.items()}
    for k,s in scores.items():
        print(k,s['trials'],'active',s['before']['active_pass'],s['after']['active_pass'],
              'hit',s['before'][HIT],s['after'][HIT],'third',
              s['before']['third_not_crossed'],s['after']['third_not_crossed'],
              'lost',s['lost'])
    (root/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
    return scores


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)
