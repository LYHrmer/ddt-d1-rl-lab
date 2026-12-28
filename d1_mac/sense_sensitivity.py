"""Open-loop sensor sensitivity, held-out stair frames only. No policy fitting."""
import argparse
from pathlib import Path
import json
import numpy as np
from .sense_estimator import model,metrics,decode,ROOT,DT
from .sense_cases import save


def run(work):
    data=np.load(work/'signals.npy')
    meta=json.loads((work/'signals.json').read_text())
    hold=np.repeat([r['stage']=='calibration' for r in meta['episodes']],
                   [r['count'] for r in meta['episodes']])
    source,y=data[hold,:75],data[hold,75:79]
    mean,std,layers=model()
    def score(x):
        out=((x-mean)/std).clip(-16.,16.)
        for i,(w,b) in enumerate(layers):
            out=np.einsum('ij,kj->ik',out,w)+b
            if i<len(layers)-1:
                out=out/(1.+np.exp(-out.clip(-80.,80.)))
        return metrics(y,decode(out))
    rng=np.random.default_rng(8322)
    results={'clean':score(source)}
    derived=[]
    def inject(kind,indices,sigma):
        x=np.zeros_like(source)
        x[:,indices]=rng.normal(0,sigma,size=x[:,indices].shape)
        if kind in ('rates','gyro'):
            where=slice(53,69) if kind=='rates' else slice(72,75)
            x[:,where]=(x[:,indices]-rng.normal(0,sigma,size=x[:,indices].shape))/DT
        derived.append(x)
        results[kind]=score(source+x)
    inject('current',slice(0,16),.1)
    inject('joint',slice(16,28),.001)
    inject('rates',slice(28,44),.01)
    inject('accel',[44,45,46,69,70,71],.1)
    inject('gyro',slice(47,50),.002)
    results['combined']=score(source+sum(derived))
    for pct in (-5,5):
        x=source.copy()
        x[:,:16]*=1.+pct*.01
        results[f'current_scale_{pct}pct']=score(x)
    save(ROOT/'sensitivity.json',results)
    for k,v in results.items():
        print(k,round(v['mae'],3),round(v['f1'],4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    run(p.parse_args().work)
