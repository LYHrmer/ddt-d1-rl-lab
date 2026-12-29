"""Predict the encoder-derived zero-torque point at FIFO release with detached measurements."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .cedar_course import courses
from .cedar_data import read,save,ROOT
from .cedar_value import design,neutral,targets,GAIN
from .pivot_eval import simulate


def episode(row):
    samples=[]
    def hook(s,a,first):
        if not first:return
        update=a.update
        last=np.zeros((4,4))
        def capture(view,pos,v,rot,gyro,q,rate):
            cmd=update(view,pos,v,rot,gyro,q,rate)
            samples.append((design(q,rate,last),neutral(q,rate)))
            last[:]=targets(cmd)
            return cmd
        a.update=capture
    r=simulate(row,'span',hook)
    x,y=map(np.array,zip(*samples))
    return x[:-1].reshape(-1,16),np.diff(y,axis=0).reshape(-1,4),[row['name'],len(x),r['state']]


def fit(pool):
    assert not (ROOT/'lock.json').exists()
    data={}
    for split in ['identify','validate']:
        x,y,rows=zip(*pool.map(episode,courses(split)))
        x,y=np.vstack(x),np.vstack(y)
        if split=='identify':
            gram=np.einsum('ni,nj->ij',x,x)
            rhs=np.einsum('ni,nj->ij',x,y)
            theta=np.linalg.solve(gram+.035*np.eye(16),rhs)
            data['weights']=theta.T.tolist()
            data['gram']=gram.tolist()
            data['rhs']=rhs.tolist()
        pred=np.einsum('ni,ij->nj',x,theta)
        mae=lambda v:np.mean(abs(v*GAIN),axis=0).tolist()
        data[split]=dict(n=len(x),rows=rows,learned=mae(y-pred),hold=mae(y))
        print(split,len(x),mae(y-pred),mae(y),flush=True)
    save('predict',data)


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:fit(pool)
