"""Recompute the revised stop branch without changing observations or movement branches."""
from .span_data import collect,save,read,courses,ROOT
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import time


def revised(job):
    return collect(job,True)


def refresh(pool,name):
    rows=read(name)
    data=np.load(ROOT/(name+'.npz'))['paths']
    jobs=[(i,row) for i,row in enumerate(courses(name)) if 'runs' in rows[i]
          and rows[i]['anchor']!='approach' and rows[i]['runs'][6]['reason']=='forecast']
    old=[]
    t=time.time()
    for (i,row),(result,path) in zip(jobs,pool.map(revised,jobs),strict=True):
        assert rows[i]['x']==result['x'] and rows[i]['tick']==result['tick']
        old.append(dict(name=row['name'],before=rows[i]['runs'][6],after=result['runs'][0]))
        rows[i]['runs'][6]=result['runs'][0]
        data[i,6]=path[6]
        if len(old)%32==0:print(name,len(old),len(jobs),round(time.time()-t,2),flush=True)
    save('stop_compare_'+name,old)
    np.savez_compressed(ROOT/(name+'.npz'),paths=data)
    save(name,rows)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    with ProcessPoolExecutor(7) as pool:
        for n in ('train','cal'):refresh(pool,n)
