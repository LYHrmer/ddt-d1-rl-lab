"""Shared initial stabilization and approach prior, no evaluation routes."""
import numpy as np
from .cedar_data import ROOT,save,read
from .cedar_value import NX,NY,NH


def initial():
    rng=np.random.default_rng(300671)
    a=rng.normal(0.,.064,(NH,NX))
    b=rng.normal(0.,.115,(NH,NH))
    c=np.zeros((NY,NX+NH))
    # Start with posture stabilization. The optimizer can change every weight.
    c[0,[0,1,4,5,6,10,11,23,31]]=[.08,-.19,.38,.21,.01,.20,.095,.11,-.15]
    c[1,0]=.14
    c[2,[0,20,22]]=[.12,.09,.12]
    c[3,[4,10,11]]=[-.13,-.52,-.23]
    c[4,[4,10,11]]=[.14,-.55,-.23]
    c[5,[4,10,11]]=[-.40,.48,.32]
    c[6,[4,10,11]]=[-.46,-.47,-.32]
    c[7:9,4]=-.90
    c[7:9,9]=.64
    c[7:9,11]=.17
    c[9,[12,13]]=[-.46,-.22]
    c[10,[14,15]]=[.25,.04]
    c[11,[0,9,28,30,31]]=[-.10,-.45,-.055,.06,-.10]
    c[12,[0,9,12,28,29,31,32,33]]=[-1.08,-.065,-.045,-.05,.26,-.07,1.72,.09]
    return dict(model=[a.tolist(),b.tolist(),c.tolist()],predict=read('predict')['weights'])


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    save('init',initial())
