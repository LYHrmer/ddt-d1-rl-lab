"""Verify the base log and rerun only arms changed by the additional decision."""
from pathlib import Path
import hashlib,sys,json
from concurrent.futures import ProcessPoolExecutor
from .tack_eval import read as base,digest as previous,summary,save,trial,actor as old
from .tack_trim import ROOT,Trim,select,observation,eligible,policy


def read(split):
    return json.loads((ROOT/(split+'.json')).read_text())


def digest():
    sources=[ROOT.parent.parent/('tack_trim'+suffix+'.py') for suffix in ('','_data','_fit','_eval')]
    sources.append(ROOT.parent.parent/'tack_funnel.py')
    data=[ROOT/n for n in ('train.jsonl','dev.jsonl','funnel.jsonl','policy.json')]
    return dict(base=previous(),extra={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+data})


def actor(name):
    return old('reef') if name=='reef' else old('tack') if name=='first' else Trim(name)


def affected(r,mode):
    for e in r['events']:
        if not e.get('joint') or 'tail' not in e:
            continue
        f=observation(e)
        if eligible(f) and select(f,mode):
            return True
    return False


def rerun(row,mode):
    hits=[]
    def trace(s,first):
        if not first:
            return
        check=s.sensors.check_contacts
        def record(p):
            check(p)
            if s.sensors.collision and not hits:
                for ids in p.d.contact.geom:
                    for obstacle,link in (ids,ids[::-1]):
                        if obstacle in s.sensors.barriers:
                            j=int(p.m.geom(obstacle).name.split('_')[-1])
                            hits.append(dict(index=j,kind=s.world.boxes[j]['kind'],
                                             link=p.m.body(p.m.geom_bodyid[link]).name))
        s.sensors.check_contacts=record
    run=trial(row,actor(mode),trace)
    assert bool(hits)==(run['state']=='collision')
    return run,hits


def paired(g):
    runs=dict(first=g['runs']['tack'],reef=g['runs']['reef'])
    hits=dict(first=g['contacts']['tack'],reef=g['contacts']['reef'])
    reuse={}
    for mode,r in g['runs'].items():
        if mode=='reef':
            continue
        if not affected(r,mode):
            runs[mode],hits[mode]=r,g['contacts'][mode]
            reuse[mode]=mode
        else:
            runs[mode],hits[mode]=rerun(g['scene'],mode)
    return dict(scene=g['scene'],runs=runs,contacts=hits,reused=reuse)


def evaluate(stage):
    snap=digest()
    if stage=='lock':
        assert not (ROOT/'lock.json').exists() and not (ROOT/'blind.json').exists()
        assert snap['base']==base('lock')
        save(ROOT/'lock.json',snap)
        return
    assert snap==read('lock')
    d=base(stage)
    assert d['weights']==snap['base']
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(paired,d['rows']))
    totals=summary(rows,stage!='history')
    assert snap==digest()
    save(ROOT/(stage+'.json'),dict(weights=snap,summary=totals,rows=rows))
    print(stage,{k:v['passed'] for k,v in totals.items()},flush=True)
    if stage=='shift':
        before=read('blind')
        assert before['weights']==snap
        save(ROOT/'combined.json',summary(before['rows']+rows))


if __name__=='__main__':
    for k in sys.argv[1:]:
        evaluate(k)
