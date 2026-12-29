"""Supplemental descriptive checks. Never imported by training or by the driver."""
import numpy as np
from .prism_eval import check,read,save
from .prism_fit import target


def summarize():
    check()
    trials={r['name']:r for r in read('probe') if 'runs' in r}
    pairs=[]
    changes=[]
    for r in read('counterfactual'):
        runs=trials[r['name']]['runs']
        y=np.array([target(a)[:6] for a in runs])
        x=np.array(r['table'])[:,:6]
        # Exact same pairs and censoring for the action-aware and zero-delta
        # references. Many contrasts share the same scene, so no iid tests.
        pairs.append((x[1:]-x[:1],y[1:]-y[:1]))
        chosen=r['choice']
        if runs[chosen]['fast'] and runs[0]['fast']:
            changes.append([x[chosen,5]-x[0,5],y[chosen,5]-y[0,5]])
    data={}
    predicted,actual=np.transpose(np.array(pairs),(1,0,2,3))
    for i,name in enumerate(('frontFoot','rearFoot','frontCalf','rearCalf','recovery','joules')):
        x=predicted[:,:,i].ravel()
        y=actual[:,:,i].ravel()
        use=np.isfinite(y)
        x,y=x[use],y[use]
        data[name]=dict(n=len(x),predictedMAE=float(np.mean(abs(x-y))),zeroMAE=float(np.mean(abs(y))),
                        corr=float(np.corrcoef(x,y)[0,1]),correctSign=int(np.sum(x*y>0)),
                        ties=int(np.sum(y==0)),negative=int(np.sum(y<0)))
    a,b=np.array(changes).T
    save('diagnostics',dict(contrasts=data,common=dict(n=len(a),predictedDeltaJ=float(a.mean()),
        measuredDeltaJ=float(b.mean()),underestimates=int(sum(a<b)),saved=int(sum(b<0)))))


if __name__=='__main__':summarize()
