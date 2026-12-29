"""Post-selection diagnostics. Shadow estimators and forecasts cannot issue actions."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math
import numpy as np
from .axis_sensor import Estimator as Inertial
from .flux_policy import estimate,clip
from .keel_sensor import Estimator
from .keel_trial import BASE,position
from .keel_eval import save,read,simulate,digest

HORIZONS=(.30,.56)


def replay(record):
    row=record['scene']
    reference=record['runs']['keel']
    imu=Inertial()
    packets=[]
    baseline=Estimator.integrate
    def log_packet(est,packet):
        # Copy calibrated measurements before either observer processes them.
        packets.append(tuple(np.asarray(x).copy() for x in packet))
        baseline(est,packet)
    errors=[]
    forecasts=[]
    hist=[]
    previous=None
    def capture(s,a,first):
        nonlocal previous
        d=s.p.d
        if not first:
            x,travel=previous
            if not a.track:hist.clear()
            elif a.track[-1][0]==a.tick:
                hist.append(a.track[-1])
                if len(hist)>=5 and row['motions']:
                    # Same detections and timestamps. The old predictor consumes
                    # up to 12 accepted samples; Keel uses up to 10.
                    c,v,acc=estimate(hist[-12:])
                    t=.02*(a.tick-1)
                    obs=hist[-1][1]
                    g=BASE['flow']
                    predictions=[]
                    for h in HORIZONS:
                        old=c+clip(v*h*(.80+.07*g[0])+acc*h*h*(.35+.08*g[1]),.32)
                        predictions.append([0.,float(old-obs),float(a.motion(h)-obs)])
                    # Associate rays with a simulated target only after both
                    # forecasts are complete. Score the actual future motion.
                    spec=min(row['motions'],key=lambda z:abs(position(z,t)-(x+obs-travel)))
                    truth=[position(spec,t+h)-position(spec,t) for h in HORIZONS]
                    forecasts.append(np.abs(np.array(predictions)-np.array(truth)[:,None]))
            for packet in packets:imu.integrate(packet)
            packets.clear()
            err=[]
            for e in (imu,s.est):
                err.append([e.travel[0]-d.qpos[0],e.travel[1]-d.qpos[1],
                            e.velocity[0]-d.qvel[0],e.velocity[1]-d.qvel[1],
                            math.degrees(np.linalg.norm(e.rot-d.xmat[s.p.b])/math.sqrt(2))])
            errors.append(err)
        previous=float(d.qpos[0]),float(s.est.travel[0])
    with patch.object(Estimator,'integrate',log_packet):
        checked=simulate(row,'keel',capture)
    assert checked==reference and imu.count==100+10*len(errors)
    return dict(name=row['name'],count=len(forecasts),samples=imu.count,
                rmse=np.sqrt(np.mean(np.square(errors),axis=0)).tolist(),
                forecastSum=np.sum(forecasts,axis=0).tolist() if forecasts else None)


def stats(rows):
    count=sum(g['count'] for g in rows)
    total=sum(np.array(g['forecastSum']) for g in rows if g['count'])
    return dict(routes=len(rows),samples=sum(g['samples'] for g in rows),
                medianRMSE=np.median([g['rmse'] for g in rows],axis=0).tolist(),
                forecastCount=count,mae=(total/count).tolist() if count else None)


if __name__=='__main__':
    lock=read('lock')
    assert lock==digest()
    records=read('test')['rows']+read('stress')['rows']
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(replay,records))
    assert digest()==lock
    results=dict(all=stats(rows),test=stats(rows[:64]),stress=stats(rows[64:]))
    save('audit.json',dict(lock=lock,rows=rows,stats=results,estimators=['inertial','keel'],
                           units=['x_m','y_m','vx_m_s','vy_m_s','rotation_chord_deg'],
                           horizons=list(HORIZONS),predictors=['stationary','flux','keel']))
    print(results['all'])
