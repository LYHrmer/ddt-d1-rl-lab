"""Post-hoc breakdown of all changed decisions, never loaded by a controller."""
import numpy as np
from .lever_eval import check,read,actor,save
from .lever_fit import labels
from .lever_review import MEASURES


def explain(net,pred,goal):
    front,rear,calf,settle,launch,fast,danger,cost,rr,cr,score,lr,lc,dt,v,gap,miss=pred.T
    a,b,c,d,e,f,g,h,i,j=net['weights']
    terms=dict(front=a*(17*np.minimum(.064,front)-22*np.maximum(.034-front,0)),
        rear=b*(15*np.minimum(.068,rear)-rr-17*np.maximum(.023-lr,0)),
        calf=c*(8*np.minimum(.074,calf)-cr-14*np.maximum(.022-lc,0)),
        recovery=-d*settle,launch=e*(launch-.45*abs(v-goal)-.08*dt),
        finish=f*fast,danger=-g*danger,energy=-h*cost/25,miss=-i*miss,
        nextRear=j*12*np.minimum(.075,gap),bias=np.array(net['bias']))
    np.testing.assert_allclose(sum(terms.values()),score,atol=1.e-5,rtol=0.)
    return terms


def audit():
    check()
    net=actor('lever')
    def values(y):
        return {k:(float(y[j]) if np.isfinite(y[j]) else None) for k,j in MEASURES.items()}
    choices=read('choices')
    rows=[z for z in read('probe') if 'runs' in z]
    results=[]
    for row,c in zip(rows,choices,strict=True):
        assert row['tick']==c['tick'] and row['name']==c['name']
        a=c['index']
        p=np.array(c['pred'])
        costs=explain(net,p,row['x'][61])
        b,r=row['runs'][0],row['runs'][a]
        truth=labels(r,row['tick'])-labels(b,row['tick'])
        results.append(dict(name=row['name'],action=a,base=b['fast'],fast=r['fast'],
            state=r['state'],contacts=r['contacts'],allFast=[v['fast'] for v in row['runs']],
            predictedDelta=values(p[a]-p[0]),observedDelta=values(truth),
            scoreDelta=float(p[a,10]-p[0,10]),
            contribution={k:float(v[a]-v[0]) for k,v in costs.items()}))
    save('probe_audit',results)
    for r in results:
        if r['fast']!=r['base']:
            terms=sorted(r['contribution'].items(),key=lambda p:-abs(p[1]))[:3]
            print(r['name'],r['action'],r['state'],r['contacts'],[(k,round(v,3)) for k,v in terms])


if __name__=='__main__':audit()
