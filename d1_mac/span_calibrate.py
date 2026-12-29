"""Held-out calibration of the rear-calf warning. Does not change pass/fail."""
import numpy as np
from .span_data import read,save,ROOT
from .span_fit import array
from .span_value import estimate,unpack
from .span_rules import build


def calibrate():
    assert not (ROOT/'lock.json').exists()
    x,y=array('cal')
    m=unpack(read('net'))
    estimates=np.array([estimate(m,a)[0] for a in x])
    error=estimates[:,:6,8]-y[:,:6,8]
    # Equal weight per context with at least one valid arm. Do not present
    # this as a coverage guarantee after changing policy or motion family.
    good=np.isfinite(error)
    values=error[good]
    weight=np.broadcast_to(1./np.maximum(1.,good.sum(axis=1,keepdims=True)),good.shape)[good]
    order=np.argsort(values)
    j=np.searchsorted(np.cumsum(weight[order]),.85*weight.sum())
    reserve=max(0.,float(values[order[j]]))
    save('calibration',dict(quantile=.85,reserve=reserve,n=len(values),contexts=int(good.any(axis=1).sum())))
    save('tree',build(read('train')))
    print('calibrated reserve',reserve,len(values),flush=True)


if __name__=='__main__':calibrate()
