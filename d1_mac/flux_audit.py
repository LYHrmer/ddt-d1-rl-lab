"""Post hoc timing and forecast diagnostic. No simulator labels reach Flux."""
from concurrent.futures import ProcessPoolExecutor
from .flux_trial import position
from .flux_eval import read,simulate,digest,save
import numpy as np


def examine(g):
    scene=g['scene']
    starts=[]
    knees=[]
    def record(s,a,first):
        p=s.p
        if first:
            starts.append(float(p.d.qpos[0]))
        else:
            starts.append(float(p.d.qpos[0]))
            knees.append(float(p.d.qpos[[9,13]].mean()))
    r=simulate(scene,'flux',record)
    assert r==g['runs']['flux']
    report=[]
    if r['fast']:
        assert len(r['actions'])==len(scene['sequence'])
        for i,event in enumerate(r['actions']):
            k=round(event['t']*50)
            end=event['duration']
            angles=knees[k:k+end]
            # Detect motions on measured joint trajectories, not the stage signal.
            pushed=next((j+1 for j,v in enumerate(angles) if v>-1.40),None)
            tucked=next((j+1 for j,v in enumerate(angles) if pushed and j+1>pushed and v<-1.67),None)
            extended=next((j+1 for j,v in enumerate(angles) if tucked and j+1>tucked and v>-1.61),None)
            result=dict(start=k,frontPush=pushed,frontTuck=tucked,frontExtend=extended,
                        minKnee=min(angles),maxKnee=max(angles))
            if scene['motions']:
                spec=scene['motions'][i]
                rail=position(spec,event['t']+.56)
                target=rail-starts[k]
                result.update(initialError=event['plan']-target,correctedError=event['corrected']-target)
            report.append(result)
    return dict(name=scene['name'],events=report)


if __name__=='__main__':
    assert read('lock')==digest()
    groups=read('test')['rows']+read('stress')['rows']
    with ProcessPoolExecutor(4) as pool:
        audits=list(pool.map(examine,groups))
    assert read('lock')==digest()
    save('audit.json',dict(lock=digest(),rows=audits))
    for key in ('frontPush','frontTuck','frontExtend','initialError','correctedError'):
        data=[e.get(key) for r in audits for e in r['events'] if e.get(key) is not None]
        print(key,len(data),min(data),max(data),np.mean(np.abs(data)))
