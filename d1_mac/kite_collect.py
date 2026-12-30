"""Offline demonstrations. Record only the deployment interface, before scoring."""
import os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .kite_course import courses
from .kite_input import sensed,encode
from .vista_eval import simulate

CACHE=Path(os.environ.get('W','.mac-cache/kite'))

def collect(scene):
    episodes=[];approach=[];brakes=[]
    def hook(s,a,first):
        if not first:return
        update=a.update
        def record(view,pos,v,r,g,q,dq):
            prev=a.start
            x=sensed(a,pos,v,r,g,q,dq) if prev is not None else None
            cmd=update(view,pos,v,r,g,q,dq)
            if a.features is not None and len(a.beams)>=2 and a.start is None and not a.veto:
                brakes.append([*a.features,a.signal])
            if prev is None and a.track and a.verified and not a.veto:
                approach.append([*sensed(a,pos,v,r,g,q,dq),float(a.start is not None)])
            if a.start==a.tick:episodes.append([])
            if (prev is not None or a.start is not None) and not a.veto:
                if a.start is not None:x=sensed(a,pos,v,r,g,q,dq)
                target=encode(cmd,a.goal)
                episodes[-1].append([*x,*target,float(a.start is None)])
            return cmd
        a.update=record
    result=simulate(scene,'vista',hook)
    return episodes,approach,brakes,int(result['fast'])

def main():
    start=time.monotonic()
    with ProcessPoolExecutor(7) as pool:
        for key in ['train','stop_train']:
            episodes=[];approach=[];brakes=[];success=[]
            for i,(eps,tag,b,ok) in enumerate(pool.map(collect,courses(key))):
                episodes.extend(eps);approach.extend(tag);brakes.extend(b);success.append(ok)
                if (i+1)%32==0:
                    print(key,i+1,len(episodes),sum(success),round(time.monotonic()-start,1),flush=True)
                    np.savez_compressed(CACHE/(key+'.npz'),lens=list(map(len,episodes)),data=np.concatenate(episodes),
                        approach=approach,brakes=brakes,success=success)
if __name__=='__main__':main()
