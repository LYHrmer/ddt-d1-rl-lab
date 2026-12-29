"""Firmware-side parameterization. Inputs are measured positions, rates and issued targets."""
import numpy as np

LIMIT=np.array([.25,.25,.4,34.])
REST=np.array([0.,.8,-1.5,0.])
TORQUE=np.array([80.,80.,80.,4.])
GAIN=np.array([450.,450.,450.,.5])
RANGE=TORQUE/GAIN
SIGN=np.array([-1.,1.,-1.,1.])


def targets(cmd):
    d,legs,steer=cmd
    u=np.empty((4,4))
    u[:,:3]=legs
    u[:,3]=np.repeat(d[2::3],2)+SIGN*steer
    return np.clip(u,-LIMIT,LIMIT)


def measured(q,rate):
    pos=q.reshape(4,4)-REST
    speed=rate.reshape(4,4)
    pos[:,3]=0.
    return pos,speed


def neutral(q,rate):
    p,d=measured(q,rate)
    return p+d*np.array([12./450]*3+[1.])


def design(q,rate,last):
    p,d=measured(q,rate)
    t=np.clip((last-neutral(q,rate))/RANGE,-1.,1.)
    return np.concatenate((np.ones((4,1)),p[:,:3],.02*d,last[:,:3],last[:,3:]*.03,t),axis=1)


def estimate(model,q,rate,last):
    x=design(q,rate,last)
    return neutral(q,rate)+np.einsum('ij,kj->ik',x,np.asarray(model))


NX,NH,NY=52,16,15
DECAY=np.array([.5]*6+[.16]*5+[.036]*5)
AMPLITUDE=np.array([.036,.05,.071,.092,9.,9.,1.5,.023])


def weights(net):
    a,b,c=map(np.asarray,net['model'])
    if a.shape!=(NH,NX) or b.shape!=(NH,NH) or c.shape!=(NY,NX+NH):
        raise ValueError('Cedar parameter shapes')
    return a,b,c


def step(model,x,h):
    a,b,c=model
    # Tanh state integrates every packet, across takeoffs and recoveries.
    candidate=np.tanh(a@x+b@h)
    state=h+DECAY*(candidate-h)
    return state,c@np.concatenate((x,state))


def bound_signed(x,lo,hi):
    # Axis travel is asymmetric. Encode the remaining positive and negative
    # displacements directly, instead of adding an offset to an illegal target.
    return x*np.where(x>=0.,np.maximum(hi,0.),np.maximum(-lo,0.))


def project(cmd,center,levels,amplitude,legacy=False):
    """Keep the existing motor FIFO and the hard servo unchanged.
    Center is estimated from encoders at command release, not from the plant.
    The reference can require saturation during launch. Never add a neural
    correction on those coordinates if no local torque authority remains.
    """
    a,legs,steer=cmd
    ref=targets(cmd)
    raw=levels*amplitude
    if legacy:
        out=legs.copy()
        for i in (0,1):
            out[2*i:2*i+2,1]+=raw[i]
            out[2*i:2*i+2,2]+=raw[i+2]
        out[:,2]+=SIGN*raw[7]
        d=a.copy()
        d[2::3]+=raw[4:6]
        result=(d,out,min(4.,max(-4.,steer+raw[6])))
    else:
        low=np.maximum(-LIMIT,center-RANGE)
        high=np.minimum(LIMIT,center+RANGE)
        # Saturated reference axes retain their safety-limited drive.
        live=(ref>=low)&(ref<=high)
        lo=np.where(live,low-ref,0.)
        hi=np.where(live,high-ref,0.)
        out=ref[:,:3].copy()
        # Position control has two independent flexion/sweep pairs, plus
        # differential knee control. Reserve only physically usable travel.
        for col,offset in ((1,0),(2,2)):
            x=np.repeat(levels[offset:offset+2],2)
            amp=np.repeat(amplitude[offset:offset+2],2)
            change=bound_signed(x,np.maximum(-amp,lo[:,col]),np.minimum(amp,hi[:,col]))
            if col==2:
                change+=bound_signed(SIGN*levels[7],np.maximum(-amplitude[7],lo[:,col]-change),
                                     np.minimum(amplitude[7],hi[:,col]-change))
            out[:,col]+=change
        # Reconstruct the wheel common modes and one differential. A nominal
        # wheel pair already clipped by firmware may be asymmetric. Preserve
        # its exact steering profile whenever it cannot be represented.
        d=a.copy()
        wheels=np.repeat(a[2::3],2)+SIGN*steer
        if np.all(abs(wheels)<=34.):
            lower=np.maximum(lo[:,3].reshape(2,2).max(1),-amplitude[4:6])
            upper=np.minimum(hi[:,3].reshape(2,2).min(1),amplitude[4:6])
            change=bound_signed(levels[4:6],lower,upper)
            d[2::3]+=change
            left=lo[:,3]-np.repeat(change,2)
            right=hi[:,3]-np.repeat(change,2)
            bottom=max(-amplitude[6],-4.-steer,max(left[1::2]),max(-right[::2]))
            top=min(amplitude[6],4.-steer,min(right[1::2]),min(-left[::2]))
            steer+=float(bound_signed(levels[6],bottom,top))
        result=(d,out,steer)
    issued=targets(result)
    applied=issued-ref
    m=applied.reshape(2,2,4).mean(1)
    u=np.r_[m[:,1],m[:,2],m[:,3],np.mean(SIGN*applied[:,3]),np.mean(SIGN*applied[:,2])]
    return result,ref,issued,raw,u
