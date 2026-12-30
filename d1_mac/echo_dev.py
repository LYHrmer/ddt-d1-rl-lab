"""Dev selection only. Use the same checkpoint rule for the paired training ablations."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from copy import deepcopy
import numpy as np
from .echo_course import courses
from .echo_policy import Echo
from .echo_data import read,save,ROOT
from .nova_eval import actor,simulate
from .nova_trial import run
from .span_stop import stopped,sustain

CANDIDATES=((5,1),(12,1),(22,1),(34,1),(22,2),(34,2))

@lru_cache(None)
def model(tag,epoch,gain):
    net=read(tag+str(epoch))
    for i in (6,7):net[i]=(np.array(net[i])*gain).tolist()
    return dict(actor('nova'),echo=net)

def trial(params):
    scene,part,choice=params
    stop=part=='stop_dev'
    plant=[]
    def trace(s,a,first):
        if first:plant.extend((s,a))
    if choice is None:r=simulate(scene,'nova',trace)
    else:r=run(scene,model('full',*choice),'echo',trace,True,Echo)
    hold=sustain(*plant,deepcopy(r)) if stop else {}
    ok=stopped(dict(scene=scene,runs={'a':r},holds={'a':hold}),'a',len(scene['sequence'])>1) if stop else r['fast']
    hazard=r['state'] in ('collision','fallen','unstopped') or hold.get('state') in ('moved','collision','fallen')
    return dict(part=part,name=scene['name'],speed=scene['speed'],ok=bool(ok),hazard=bool(hazard),
        state=r['state'],reason=r['reason'],hits=r['contacts'],hold=hold,energy=r['end']['joules'])

def select(pool):
    scenes=[(s,k) for k in ('dev','inspect','stop_dev') for s in courses(k)]
    records={};metrics={}
    for variant in (None,*CANDIDATES):
        name='nova' if variant is None else str(variant[0])+'x'+str(variant[1])
        rows=records[name]=list(pool.map(trial,[(s,k,variant) for s,k in scenes]))
        ordinary,challenge,stops=[sum(r['ok'] for r in rows if r['part']==k) for k in ('dev','inspect','stop_dev')]
        harm=sum(r['hazard'] for r in rows)
        strata=[[r for r in rows if r['part']=='inspect' and (r['speed']<2.)==low] for low in (True,False)]
        rates=[sum(r['ok'] for r in group)/len(group) for group in strata]
        common=[r['energy']-p['energy'] for r,p in zip(rows,records['nova']) if r['ok'] and p['ok'] and r['part']!='stop_dev']
        score=ordinary+challenge+stops-.75*harm
        metrics[name]=dict(choice=variant,ordinary=ordinary,challenge=challenge,stops=stops,hazards=harm,
            rates=rates,rank=[score,-harm,min(rates),-float(np.mean(common))])
        print(name,metrics[name],flush=True)
    pick=max(list(metrics)[1:],key=lambda name:metrics[name]['rank'])
    save('dev',records)
    save('selection',dict(pick=pick,scores=metrics,choice=metrics[pick]['choice']))
    save('final',model('full',*metrics[pick]['choice']))
    print('SELECTED',pick,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(7) as pool:select(pool)
