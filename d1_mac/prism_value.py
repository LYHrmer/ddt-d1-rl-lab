"""The deployable discrete action-value function. No rollout or plant import."""
import numpy as np

# Units after decoding are m, dimensionless recovery cost, J and probabilities.
OFFSET=np.array([.055,.072,.115,.096,.08,1120.,0.,0.,0.,0.,0.,.055,.072,.115,.096])
SCALE=np.array([.040,.05,.045,.054,.06,110.,1.,1.,1.,1.,1.,.040,.05,.045,.054])


def unpack(net):
    return [(np.array(m['mu']),np.array(m['scale']),
             [(np.asarray(w),np.asarray(b)) for w,b in m['layers']]) for m in net['ensemble']]


def predict(models,x):
    votes=[]
    for mu,std,layers in models:
        a=np.clip((np.asarray(x)-mu)/std,-3.,3.)
        for i,(w,b) in enumerate(layers):
            a=np.einsum('ij,j->i',w,a)+b
            if i+1<len(layers):a=np.tanh(a)
        q=a.reshape(-1,15)*SCALE+OFFSET
        q[:,6:11]=1./(1.+np.exp(-np.clip(q[:,6:11],-25,25)))
        votes.append(q)
    y=np.mean(votes,axis=0)
    y[:,:4]=np.clip(y[:,:4],0.,.20)
    y[:,4]=np.maximum(y[:,4],0.)
    y[:,11:]=np.clip(y[:,11:],0.,y[:,:4])
    return y


def rank(y,weights,mode):
    a,b,c,d,e,f,g=weights
    if mode=='no_energy':g=0.
    if mode=='no_landing':f=0.
    if mode=='no_tail':c=d=0.
    n=2 if mode=='no_calf' else 4
    gap=y[:,:n].min(axis=1)
    lower=y[:,11:11+n].min(axis=1)
    risk=y[:,6:6+n].sum(axis=1)
    q=(-a*y[:,10]-b*risk-c*np.maximum(0.,.028-lower)*25+d*np.minimum(lower,.054)*14
       +e*np.minimum(gap,.068)*14-f*y[:,4]*5.-g*(y[:,5]-1100.)*.01)
    return np.column_stack((y[:,:11],q,y[:,11:]))


def decide(model,models,x,mode):
    if mode=='rule':
        i=model['table'][sum(x[4]+model['acc']*x[5]>cut for cut in model['cuts'])]
        return dict(index=i)
    if mode=='constant':return dict(index=model['fixed'])
    y=predict(models,x)
    table=rank(y,model['weights'],mode)
    decision=dict(index=int(table[:,11].argmax()))
    if mode=='prism':decision['pred']=table.round(8).tolist()
    return decision
