"""Run both controllers on the exact archived simulator, including its original mocap clock."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import pulse_moving,flux_trial
from .flux_eval import simulate,digest,read,prior,save,describe,regression


def replay(record):
    scene=record['scene']
    if 'motion' not in scene:
        return regression(record)
    # t + 0.002 and (k + 1) * 0.002 are not bit-identical. Reuse the
    # source evaluator for historical single movers, without any tolerance.
    with patch.object(flux_trial,'create',pulse_moving.moving),patch.object(flux_trial,'Audit',pulse_moving.Sweep):
        pulse=simulate(scene,'pulse')
        assert {k:pulse[k] for k in record['runs']['pulse']}==record['runs']['pulse'],scene['name']
        return dict(scene=scene,runs=dict(pulse=pulse,flux=simulate(scene,'flux')))


if __name__=='__main__':
    assert read('lock')==digest()
    batch=[g for name in ('test','stress','moving') for g in prior(name)['rows']]
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(replay,batch))
    assert read('lock')==digest()
    save('regression.json',dict(lock=digest(),rows=rows,stats=describe(rows)))
    for name in ('test','stress','moving'):
        print(name,[(k,sum(g['runs'][k]['fast'] for g in rows if g['scene']['name'].startswith(name))) for k in ('pulse','flux')])
