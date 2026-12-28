"""Two small regularised logistic heads forecast prolonged loss of drive and tilt."""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math
import numpy as np
from .phase_cases import ROOT

FIELDS=('command','deficit','filtered','odometer_error','pitch','rate','preview','abs_preview',
        'outward','front_effort','rear_effort','forward_peak','leftover','support','bias',
        'slip','front_contact','rear_contact','total','pressure_age','pitch_age','low_speed_age')
HORIZON=(5,16)


def features(row,state):
    cmd,v,od,pitch,gyro,f,r,share,b,_,gain,af,ar,lf,lr=row[:15]
    e=cmd-v
    lean=pitch+.105*gyro
    drive=max(f,r)
    filtered,age,tilt,slow=state
    filtered=.65*filtered+.35*e
    age=.78*age+.22*max(0.,drive-3.)
    tilt=.84*tilt+.16*abs(lean)
    slow=.81*slow+.19*max(0.,.28-v)
    left=lf/(lf+105.)
    right=lr/(lr+105.)
    slip=min(1.,abs(af-v)+abs(ar-v))
    x=(cmd,e,filtered,cmd-od,pitch,gyro,lean,abs(lean),pitch*gyro,f,r,drive,
       max(abs(f),abs(r)),share,b,slip,left,right,min(1.,(lf+lr)/500.),age,tilt,slow)
    return x,(filtered,age,tilt,slow)


@lru_cache(None)
def risk_model():
    data=json.loads((ROOT/'risk.json').read_text())
    w=np.array(data['coef'],float)
    if (data['features']!=list(FIELDS) or data['horizon']!=list(HORIZON)
            or w.shape!=(2,len(FIELDS)+1) or not np.isfinite(w).all()):
        raise ValueError('Unexpected phase risk model')
    w.flags.writeable=False
    return w


def forecast(x,w):
    a,b=w[:,0]+w[:,1:]@np.asarray(x)
    return (1./(1.+math.exp(-min(40.,max(-40.,a)))),1./(1.+math.exp(-min(40.,max(-40.,b)))))


def prepare(z):
    state=(0.,)*4
    xs=[]
    for row in z:
        x,state=features(row,state)
        xs.append(x)
    # 100 to 320 ms ahead, measured only at active stair control ticks.
    n=len(z)-HORIZON[1]
    if n<=0:return np.empty((0,len(FIELDS))),np.empty((0,2))
    def ahead(col):
        return np.column_stack([z[k:k+n,col] for k in range(HORIZON[0],HORIZON[1]+1)])
    return np.array(xs[:n]),np.column_stack(((ahead(1)<.14).sum(1)>=7,(abs(ahead(3))>.46).sum(1)>=3))


def train(x,y):
    mean=x.mean(0)
    scale=x.std(0).clip(.001)
    z=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    coef=[]
    for target in y.T:
        w=np.zeros(z.shape[1])
        # Balanced only moderately, to retain a low rate of false interventions.
        cost=1.+target*3.
        reg=np.diag([0.]+[15.]*(len(w)-1))
        for i in range(18):
            p=1./(1.+np.exp(-np.clip(z@w,-32.,32.)))
            h=(z.T*(cost*p*(1.-p)))@z+reg
            step=np.linalg.solve(h,z.T@(cost*(p-target))+reg@w)
            w-=step
            if abs(step).max()<1e-7:break
        w[1:]/=scale
        w[0]-=mean@w[1:]
        coef.append(w)
    return np.asarray(coef)


def peak(z,w):
    state=(0.,)*4
    x=[]
    for r in z:
        v,state=features(r,state)
        x.append(v)
    if not x:return 0.
    p=np.asarray(x)@w[:,1:].T+w[:,0]
    return float(1./(1.+np.exp(-p.max().clip(-40,40))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    a=p.parse_args()
    rows=json.loads((a.work/'wheel.json').read_text())
    traces=[np.load(a.work/f'wheel-{i}.npy') for i in range(len(rows))]
    samples=[prepare(z) for z in traces]
    x,y=(np.concatenate(t) for t in zip(*samples))
    w=train(x,y)
    scores=[peak(z,w) for z in traces]
    ok=np.array([c['wheel']['passed'] for c in rows])
    # Starting point for policy search. Finalists can choose a more conservative cut.
    gate=float(np.quantile(np.array(scores)[ok],.945))
    data=dict(features=FIELDS,coef=w.tolist(),gate=gate,horizon=HORIZON,n=len(x),
              positives=y.sum(0).tolist(),thresholds=[])
    for q in (.90,.925,.945,.96,.975,.985,.995):
        t=float(np.quantile(np.array(scores)[ok],q))
        active=np.array(scores)>=t
        summary=[q,t,int(sum(active&~ok)),int(sum(active&ok))]
        data['thresholds'].append(summary)
        print(summary)
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'risk.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    (a.work/'peaks.json').write_text(json.dumps(scores,allow_nan=False))
if __name__=='__main__':main()
