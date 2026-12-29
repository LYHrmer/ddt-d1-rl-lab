"""A recurrent residual actor. No environment, labels, counts of obstacles or rollouts."""
import numpy as np

NX=36
NH=12
NY=11
# Input-to-state, state-to-state and skip-connected motor readout.
SHAPES=((NH,NX),(NH,NH),(NY,NX+NH))
SIZE=sum(a*b for a,b in SHAPES)


def unpack(w):
    v=np.asarray(w)
    assert v.shape==(SIZE,)
    result=[]
    for n,k in SHAPES:
        result.append(v[:n*k].reshape(n,k))
        v=v[n*k:]
    return result


def step(model,x,h,mode):
    a,b,c=model
    z=np.asarray(x)
    if mode=='no_memory':h=np.zeros(NH)
    candidate=np.tanh(a@z+b@h)
    # Two time scales. Hidden state persists through resets of the motor primitive.
    h=h+(candidate-h)*np.array([.38]*6+[.085]*6)
    y=c@np.concatenate((z,h))
    return h,y


def approach(w,z):
    return np.asarray(w)@np.asarray(z)


def critic(models,inputs):
    # Matched reward changes are learned offline. Only the current sensory
    # prefix and the recurrent state reach inference.
    values=[]
    for m in models:
        z=(np.asarray(inputs)-np.asarray(m['mu']))/np.asarray(m['scale'])
        z=np.clip(z,-3.,3.)
        for w,b in m['layers']:
            z=np.tanh(np.einsum('ij,j->i',np.asarray(w),z)+np.asarray(b))
        if z.shape not in ((1,),(2,)) or not np.isfinite(z).all():
            raise FloatingPointError("intervention value")
        # x[1] is the load flag, not the course ID or an obstacle index.
        values.append(float(z[0] if len(z)==1 or inputs[1]>=.5 else z[1]))
    return float(sum(values)/len(values))
