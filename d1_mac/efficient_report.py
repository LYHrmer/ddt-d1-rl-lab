"""Build a paired scorecard. Never extrapolate equal-work timings to a full run."""
import argparse
import json
from pathlib import Path

from . import confidence_holdout as prior
from .d435_run import digest
from .efficient_plot import ERROR, HIT, STRICT, MODES, timing_rows, score_rows


def compact(g):
    result = dict(trials=g['trials'],shared_hit=g['shared_hit'])
    fields = ('active_pass',HIT,STRICT,'stalled','rear23_free',ERROR,
              'rear_upward_impulse_ns','rear2_edge_mm','rear3_edge_mm')
    for mode in MODES:
        result[mode] = {k:g[mode][k] for k in fields}
    return result


def aggregate(groups):
    n = sum(g['shared_hit'] for g in groups)
    result = dict(trials=sum(g['trials'] for g in groups),shared_hit=n)
    for mode in MODES:
        arm = result[mode] = {}
        for k in ('active_pass',HIT,STRICT,'stalled'):
            arm[k] = sum(g[mode][k] for g in groups)
        for k in (ERROR,'rear_upward_impulse_ns'):
            vals = [g[mode][k] for g in groups]
            if any(v['valid']!=g['shared_hit'] for v,g in zip(vals,groups)):
                raise ValueError('Missing paired values for '+k)
            arm[k] = sum(v['mean']*v['valid'] for v in vals if v['valid'])/n if n else None
    return result


def equal(label,rows):
    n = sum(r['n'] for r in rows)
    return dict(label=label,scope='equal',before_n=n,after_n=n,
                **{k:sum(r[k] for r in rows) for k in ('before_s','after_s')})


def report(root):
    def load(name):
        return json.loads((root/name).read_text())

    fit,ev = load('fit/fit.json'),load('audit.json')
    if digest(root/'fit/final.npz')!=ev['after_sha256'] or fit['sha256']!=ev['after_sha256']:
        raise ValueError('Different policy evaluated')
    scores,totals = {},{}
    for name in ('common','fresh'):
        s = load(name+'/summary.json')
        if any(s[k]!=ev[k] for k in ('before_sha256','after_sha256')):
            raise ValueError('Different policies in '+name)
        scores[name] = {k:dict(compact(s[k]),bands={'fast':compact(s[k]['bands']['fast'])})
                        for k in prior.SCENARIOS}
        totals[name] = aggregate(list(scores[name].values()))
    result = dict(scores=scores,totals=totals,policy=fit['sha256'],baseline=ev['before_sha256'],
                  selection_s=fit['selection_s'],extra_s=ev['extra_s'],
                  fit_and_common_s=fit['fit_s']+ev['common_s'],reused=ev['reused'])
    list(score_rows(result))
    if (root/'baseline.json').exists():
        orig,bench,old = load('baseline.json'),load('equal.json'),load('refit.json')
        if (not all(orig['archive_equal'].values()) or not all(old['archive_equal'].values())
                or orig['baseline']!=ev['before_sha256'] or old['sha256']!=orig['baseline']):
            raise ValueError('Previous workflow did not reproduce the published release')
        if len({fit['jobs'],ev['jobs'],orig['audit_jobs'],bench['jobs'],old['jobs']})!=1:
            raise ValueError('Benchmarks used different worker counts')
        result['timings'] = [
            equal('等量训练',bench['train']),equal('等量评估',bench['audit']),
            dict(label='策略训练',scope='workflow',before_s=orig['train_s'],after_s=fit['training_s'],
                 before_n=orig['train_n'],after_n=fit['training_n']),
            dict(label='配对评估',scope='workflow',before_s=orig['audit_s'],after_s=ev['common_s'],
                 before_n=orig['audit_n'],after_n=ev['common_n'])]
        result['refit_and_common_s'] = old['fit_s']+orig['audit_s']
        for row,ratio,saving in timing_rows(result):
            print(row['label'],round(ratio,2),'x',round(saving,2),'%')
    (root/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(totals,indent=2))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    report(p.parse_args().root)
