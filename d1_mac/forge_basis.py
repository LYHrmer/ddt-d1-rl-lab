"""Learn motion features from actual hidden-state occupancy, without a phase coordinate."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .forge_course import courses
from .forge_data import save,ROOT
from .nova_eval import simulate

def gather(s):
    data=[]
    def sample(a,u,base,x):
        data.append([*a.h,*u,*x[:6]])
    def start(s,a,first):
        if first:a.tap=sample
    r=simulate(s,'nova',start)
    return dict(name=s['name'],passed=r['fast'],state=r['state'],contacts=r['contacts'],
        ticks=len(data),reason=r['reason'],energy=r['end']['joules']),data

def fit():
    scenes=list(courses('train'))[:128]
    with ProcessPoolExecutor(7) as pool:
        records,actions=zip(*pool.map(gather,scenes))
    z=np.array([i for row in actions for i in row])
    x=z[:,:64]
    rng=np.random.default_rng(956820)
    # k-means++ centers on the GRU. No motor, time or physical label used in clustering.
    centers=[x[0]]
    d=np.full(len(x),np.inf)
    for i in range(13):
        d=np.minimum(d,np.sum((x-centers[-1])**2,1))
        centers.append(x[rng.choice(len(x),p=d/d.sum())])
    c=np.array(centers)
    for _ in range(45):
        j=np.argmin((c*c).sum(1)-2*np.einsum('ij,kj->ik',x,c),axis=1)
        c=np.array([x[j==i].mean(0) for i in range(len(c))])
    width=np.sort(((c[:,None]-c)**2).sum(-1),axis=1)[:,1:3].mean(1)
    activity=np.array([np.mean(z[j==i,64:70],0) for i in range(len(c))])
    save('basis',dict(centers=c.tolist(),width=width.tolist(),occupancy=np.bincount(j).tolist(),
         mean=activity.tolist(),sources=records))
    print('basis',len(x),sum(r['passed'] for r in records))
    for i,(u,w) in enumerate(zip(activity,width)):
        print(i,int((j==i).sum()),round(w,2),u.round(2))

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    fit()
