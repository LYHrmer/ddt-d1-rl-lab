"""Choose checkpoints without opening any acceptance stream."""
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from .forge_train import trial,model,SEEDS,start
from .forge_course import courses
from .forge_data import ROOT,read,save

def candidates():
    source={str(k):read('training_'+str(k)) for k in SEEDS}
    assert all(len(t)==36 for t in source.values())
    choices={'initial':start()}
    for i in (12,24,36):
        choices['pool'+str(i)]=np.mean([log[i-1]['w'] for log in source.values()],axis=0)
    for k,v in source.items(): choices[k]=np.array(v[-1]['w'])
    return choices

def report(rows):
    def stats(part):
        js=[t for t in rows if t['name'].startswith('forge_'+part)]
        return [sum(int(r['ok']) for r in js),sum(int(r['harm']) for r in js)]
    dh,ih,bh=[stats(s) for s in ('dev','inspect','stop_dev')]
    legs=[sum(int(t['ok']) for t,s in zip(rows[64:128],courses('inspect')) if (s['speed']<2)==low) for low in (True,False)]
    return dict(dev=dh,inspect=ih,braking=bh,lowHigh=legs,
                rank=[dh[0]+ih[0]+bh[0]-.75*(dh[1]+ih[1]+bh[1]),bh[0],min(legs),-sum(t['energy'] for t in rows if t['ok'])])

def compare(pool,choices):
    scenes=[(s,p=='stop_dev') for p in ('dev','inspect','stop_dev') for s in courses(p)]
    result={k:[] for k in choices}
    jobs=[(s,w,stop) for s,stop in scenes for w in choices.values()]
    for i,row in enumerate(pool.map(trial,jobs,chunksize=len(choices))):
        result[list(choices)[i%len(choices)]].append(row)
    stats={k:report(rows) for k,rows in result.items()}
    for k,v in stats.items():print(k,v,flush=True)
    return result,stats

def main():
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    choices=candidates()
    with ProcessPoolExecutor(int(os.environ.get('D1_FORGE_WORKERS','8'))) as pool:
        rows,stats=compare(pool,choices)
    winner=max([k for k in choices if k!='initial'],key=lambda k:stats[k]['rank'])
    print('selected',winner,flush=True)
    save('development',dict(chosen=winner,summary=stats,rows=rows))
    save('first',model(choices[winner]))
if __name__=='__main__':main()
