"""Post-episode rewards and credit masks. None of these arrays are policy features."""
import numpy as np

def hazard_score(row,j):
    ok,touched,called,f,b,c,d=row['rails'][j]
    # Both shins and both feet have independent terms. Do not reward a
    # spacious rear if the front hits before the rear reaches the rail.
    limiting=min(f,b,c,d)
    return (4.*ok-1.6*touched+.4*called+15.*limiting+
            4.*(min(f,.065)+min(b,.065))+2.*(min(c,.045)+min(d,.045)))

def credit(data,indices,first_only,cut=False):
    # One comparison within each start. Score failures even when the
    # second rail has no action. No policy sees the number of obstacles.
    rows=[data[i] for i in indices]
    n=rows[0]['n']
    scores=np.array([[hazard_score(r,k) for k in range(n)] for r in rows])
    delta=scores[0]-scores[1]
    both=all(r['ok'] for r in rows)
    route=3.5*(int(rows[0]['ok'])-int(rows[1]['ok']))
    route-=2.5*(int(rows[0]['state']=='fallen')-int(rows[1]['state']=='fallen'))
    route-=.012*(rows[0]['energy']-rows[1]['energy'])/n if both else 0.
    route-=1.5*(rows[0]['peak']-rows[1]['peak'])+2.5*(rows[0]['recovery']-rows[1]['recovery'])
    # Isolate actual second-rail credit on interventions confined to jump 1.
    # Counterfactual cut removes all downstream credit for that jump.
    same=all(r['rails'][0][0] for r in rows)
    future=float(delta[1]) if n>=2 and same else 0.
    if first_only:
        full=delta[0]+(.95*future+route if not cut else 0.)
        return np.array([np.tanh(full/.9)]),future
    if cut:return np.tanh(delta/.9),future
    return np.tanh((np.cumsum(delta[::-1])[::-1]+route)/1.3),future

def masks(x,returns):
    # Ordinary approach -> current jump index, determined from past requests.
    active=x[:,65]>0
    ready=(x[:,25]>.99)&(x[:,22]==0)&(x[:,67]==0)
    j=np.cumsum(x[:,66]).astype(int)-active.astype(int)
    ok=(j>=0)&(j<len(returns))
    weight=np.zeros((len(x),9),np.float32)
    weight[:,0]=ready
    weight[:,1]=active
    weight[:,2:]=active[:,None]
    weight[~ok]=0.
    res=np.zeros(len(x),np.float32)
    res[ok]=returns[j[ok]]
    weight/=np.maximum(weight.sum(0),1.)
    return weight,res
