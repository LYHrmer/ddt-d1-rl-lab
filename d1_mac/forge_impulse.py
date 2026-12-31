from .forge_refine import actor,step_size,courses,run,Forge,ProcessPoolExecutor,np
from .forge_data import ROOT,save
from .forge_train import one
def job(scene):
    result=[]
    for advance,traction,lead in [(0,0,0),(.95,0,0),(0,.42,0),(.8,.38,0),(.8,.38,.033),(0,0,-.03)]:
        w=actor(np.zeros_like(step_size()))
        cp=dict(w['forge'])
        q=np.array(cp['refine']);q[84]=advance;q[93]=lead;cp['refine']=q
        d=np.array(cp['latent']);d[[2,5],-1]+=traction;cp['latent']=d
        r=run(one(scene),dict(w,forge=cp),'forge',controller=Forge)
        result.append([r['fast'],r['contacts'],r['reason'],r['bodyMin'][0],r['end']['joules'],r['actions'][0]['speed'] if r['actions'] else None])
    return result
if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    from collections import Counter
    scenes=[s for s in courses('train') if s['speed']<1.94][:60]
    with ProcessPoolExecutor(3) as pool:
        r=list(pool.map(job,scenes))
    save('impulse',dict(names=[s['name'] for s in scenes],trials=r))
    for item in zip(*r):
        print(sum(a for a,*_ in item),Counter(b[0][1][0]+b[0][1][2:] if b else str(c) for a,b,c,*_ in item if not a),np.round(np.median([d for a,b,c,d,e,v in item if a],axis=0),3),round(np.mean([e for a,b,c,d,e,v in item if a])),round(np.mean([v for a,b,c,d,e,v in item if a]),3))
