"""Contact load inference from the motor/IMU bus. No physics engine dependency."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from .sense_bus import features,KT,DT

ROOT=Path(__file__).parent/'results/stair_sense'
VERSION='sense-bus-1'
WIDTH=(75,128,96,64,8)


@lru_cache(None)
def model():
    w=json.loads((ROOT/'estimator.json').read_text())
    if w['version']!=VERSION or w['kt']!=KT.tolist() or w['dt']!=DT:
        raise ValueError('Wrong sensor calibration')
    pairs=[(np.asarray(a),np.asarray(b)) for a,b in w['layers']]
    mean,std=np.array(w['mean']),np.array(w['std'])
    if mean.shape!=(75,) or std.shape!=(75,) or np.any(std<=0) or len(pairs)!=len(WIDTH)-1:
        raise ValueError('Malformed estimator')
    for (a,b),n,m in zip(pairs,WIDTH[:-1],WIDTH[1:],strict=True):
        if a.shape!=(m,n) or b.shape!=(m,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Malformed estimator layer')
    return mean,std,pairs


def decode(out):
    # Classifier rejects residual forces from airborne wheels.
    return np.where(out[...,4:]< -1.5,0.,(out[...,:4]*125.).clip(0.,1800.))


def predict(packet):
    mean,std,layers=model()
    x=((features(packet)-mean)/std).clip(-16.,16.)
    for i,(w,b) in enumerate(layers):
        x=np.einsum('ij,j->i',w,x)+b
        if i+1<len(layers):
            x=x/(1.+np.exp(-np.clip(x,-80.,80.)))
    if not np.isfinite(x).all():
        raise ValueError('Invalid sensor bus')
    return decode(x).tolist()


def metrics(y,z):
    diff=np.abs(y-z)
    p,q=y>18.,z>18.
    tp=int((p&q).sum())
    return dict(samples=y.size,mae=float(diff.mean()),rmse=float(np.sqrt(np.mean(diff**2))),
                p95=float(np.quantile(diff,.95)),f1=2*tp/max(1,int(p.sum()+q.sum())),
                recall=tp/max(1,int(p.sum())),precision=tp/max(1,int(q.sum())),
                bias=float((z-y).mean()))
