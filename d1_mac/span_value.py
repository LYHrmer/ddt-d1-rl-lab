"""A temporal decoder and paired outcome heads. Input is a recorded sensor prefix."""
import numpy as np

# raw 0:11 = binary outcomes, energy, peak, calf gap, two progress indicators
# raw 11: = 24 time steps of body orientation, gyro, velocity and four legs
CENTER=np.array([0.]*6+[2110.,.16,.08,0.,0.]+([0.]*6+[2.1,0.]+[0.,.8,-1.54,28.]*4)*24)
SCALE=np.array([1.]*6+[260.,.12,.06,1.,1.]+([.08,.1,.055,1.,1.5,.55,.55,.19]+[.04,.19,.31,7.]*4)*24)
BINARY=[0,1,2,3,4,5,9,10]


def unpack(net):
    return [(np.array(m['mu']),np.array(m['std']),
             [(np.asarray(w),np.asarray(b)) for w,b in m['layers']]) for m in net['models']]


def estimate(models,x):
    votes=[]
    for mu,std,layers in models:
        a=np.clip((np.asarray(x)-mu)/std,-3.,3.)
        for i,(w,b) in enumerate(layers):
            if i==3:a=a.reshape(7,-1)
            a=np.einsum('...j,ij->...i',a,w)+b
            if i<3:a=np.tanh(a)
        z=a*SCALE+CENTER
        z[:,BINARY]=1./(1.+np.exp(-np.clip(z[:,BINARY],-24,24)))
        votes.append(z)
    y=np.mean(votes,axis=0)
    y[:,7]=np.maximum(y[:,7],0.)
    y[:,8]=np.clip(y[:,8],0.,.20)
    return y[:,:11],y[:,11:].reshape(7,24,24)


def rank(outcome,paths,x,weights,mode,reserve):
    a,b,c,d,e,f,g,h,i,j=weights
    if mode=='no_path':h=i=j=0.
    if mode=='no_second':a=b=c=e=0.
    if mode=='no_energy':g=0.
    if mode=='no_calf':f=0.
    peak=np.max(abs(paths[:,:,1]),axis=1)
    rate=np.max(abs(paths[:,:,4]),axis=1)
    speed=paths[:,-1,6]
    # Penalize an axially asymmetric extension when pitching rapidly.
    knee=abs(paths[:,:,10]+paths[:,:,14]-paths[:,:,18]-paths[:,:,22])*.5
    lift=np.max(knee*(.35+abs(paths[:,:,4])),axis=1)
    p=outcome.T
    z=(a*p[0]+.22*p[9]+b*p[10]+c*p[1]-d*(p[2]+1.6*p[3])
       -e*p[4]-f*(p[5]+24.*np.maximum(0.,.020+reserve-p[8]))-g*(p[6]-2110.)*.01
       -h*(peak*4.+rate*.23)-i*lift-j*abs(speed-x[3]))
    # A safe stop has no complete-course energy or second-jump labels.
    # Only the observed stop, collision and fall outcomes and sensor evidence
    # contribute to its value. The optical penalty is soft, not a veto.
    z[6]=c*p[1,6]-d*(p[2,6]+1.6*p[3,6])-.95*max(0.,2.-x[25])
    # A latched stop requires a recent observed target. Never infer an
    # obstacle or a clear path from lost frames. Baseline guards always run.
    if x[26]<2 or x[19]>.14 or mode=='no_stop':z[6]=-100.
    return np.column_stack((outcome,peak,rate,speed,z))


def policy(net,models,x,mode):
    y,path=estimate(models,x)
    pred=rank(y,path,x,net['weights'],mode,net['reserve'])
    stage=int(np.argmax(x[:3]))
    pred[:6,14]+=np.array(net['bias'][stage])
    allowed=6 if x[26]<2 or x[19]>.14 or mode=='no_stop' else 7
    pick=int(pred[:allowed,14].argmax())
    if mode!='span':return dict(index=pick)
    return dict(index=pick,path=path[pick].round(7).tolist(),pred=pred.round(7).tolist())
