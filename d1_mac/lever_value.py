"""Paired return prediction. Only deployment-side math lives in this file."""
import numpy as np

# A network outputs a reference vector and six conditional differences.
# The final (braking) stage uses absolute logits for continue, slow and stop.
CENTER=np.array([.075,.07,.10,.24,0.,0.,0.,0.,0.,0.,0.,.07,.10,1.84,2.1,.07,0.])
SCALE=np.array([.045,.045,.05,.18,1.,1.,1.,30.,1.,1.,1.,.045,.05,.35,.2,.05,1.])
BINARY=[4,5,6,8,9,16]


def unpack(net):
    def models(key):
        return [(np.asarray(m['mu']),np.asarray(m['std']),
                 [(np.asarray(w),np.asarray(b)) for w,b in m['layers']]) for m in net[key]]
    return models('models'),models('brakes')


def sigmoid(z):
    return 1./(1.+np.exp(-np.clip(z,-24.,24.)))


def estimate(models,x,brake=False,direct=False):
    votes=[]
    for mu,std,layers in models:
        a=np.clip((np.asarray(x)-mu)/std,-3.,3.)
        for i,(w,b) in enumerate(layers):
            a=np.einsum('ij,j->i',w,a)+b
            if i+1<len(layers):a=np.tanh(a)
        if brake:
            y=sigmoid(a.reshape(3,3))
        else:
            raw=a.reshape(7,17)
            if not direct:raw[1:]+=raw[0]
            raw[:,7]-=raw[0,7]
            y=raw*SCALE+CENTER
            y[:,BINARY]=sigmoid(y[:,BINARY])
        votes.append(y)
    return np.mean(votes,axis=0)


def bound(y,reserve):
    z=y.copy()
    z[:,[0,1,2,15]]=np.clip(z[:,[0,1,2,15]],0.,.20)
    z[:,3]=np.maximum(z[:,3],0.)
    z[:,11:13]=np.minimum(z[:,1:3],z[:,11:13]-reserve)
    return z


def choose(models,net,x,stage,mode='lever'):
    if stage=='brake':
        y=estimate(models[1],x,True)
        # All three are measured continuations of the same approach. A
        # discretionary stop gives up the opportunity to finish the route.
        a,b,c=net['stop']
        score=2.*y[:,0]+a*y[:,1]-b*y[:,2]+np.array([0.,-.055,-c])
        # Give early *successful* braking a small premium over waiting for
        # a later hard veto; an unsuccessful stop gets no such premium.
        score[2]+=.55*a*y[2,1]
        index=int(score[:2 if mode=='no_stop' else 3].argmax())
        table=np.column_stack((y,score))
    else:
        raw=estimate(models[0],x,direct=mode=='direct')
        if mode=='template':
            raw=raw[0]+np.array(net['template'])
            raw[:,BINARY]=np.clip(raw[:,BINARY],0.,1.)
        table=bound(raw,net['reserve'])
        front,rear,calf,recover,next_jump,complete,danger,cost,rr,cr,_,lr,lc,dt,v,gap,miss=table.T
        a,b,c,d,e,f,g,h,i,j=net['weights']
        if mode=='no_rear':b=0.
        if mode=='no_calf':c=0.
        if mode=='no_recovery':d=0.
        if mode=='no_next':e=0.
        if mode=='no_success':f=0.
        if mode=='no_energy':h=0.
        if mode=='no_miss':i=0.
        if mode=='no_future_gap':j=0.
        # Penalize one-sided risk shifts even if average clearance improves.
        score=(a*(17.*np.minimum(.064,front)-22.*np.maximum(.034-front,0.))+
               b*(15.*np.minimum(.068,rear)-rr-17.*np.maximum(.023-lr,0.))+
               c*(8.*np.minimum(.074,calf)-cr-14.*np.maximum(.022-lc,0.))-
               d*recover+e*(next_jump-.45*abs(v-x[61])-.08*dt)+
               f*complete-g*danger-h*cost/25.-i*miss+j*np.minimum(.075,gap)*12.+net['bias'])
        table[:,10]=score
        index=int(score.argmax())
    return dict(index=index,pred=table.round(7).tolist())
