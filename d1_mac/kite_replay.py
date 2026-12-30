"""Offline OEM D1 side-by-side review, reconstructed only from sealed runs."""
from pathlib import Path
import sys,json,hashlib
import mujoco as mj
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .axis_replay import DT,body,command
from .prism_replay import LimbLog
from .p0_replay import assets,archive,compact
from .kite_eval import simulate,read,check
from .kite_data import save
from .span_stop import stopped

HERE=Path(__file__).parent

def make(job):
    parts,(split,record,ref,film)=job
    scene=record['scene']
    env=None
    tracks=[]
    for mode in (ref,'kite'):
        frames=[];bars=[]
        ids=log=plant=start=None
        def capture(s,a,first):
            nonlocal env,ids,log,plant,start
            p=s.p;m=p.m
            if first:
                plant=p;start=p.d.time
                snap=s.snapshot()
                scenery={k:snap[k] for k in ('course','profile','width','goal','boxes','surfaces')}
                assert env is None or env==scenery
                env=scenery
                ids=np.flatnonzero((m.geom_group==2)&(m.geom_type==mj.mjtGeom.mjGEOM_MESH))
                vendor=[i for i in ids if not m.body(m.geom_bodyid[i]).name.startswith('d435')]
                assert len(vendor)==22 and len(set(m.geom_dataid[vendor]))==11 and len(ids)==parts
                bars.extend(m.geom('barrier_'+str(i)).id for i in range(len(scenery['boxes'])))
                log=LimbLog(s,bars)
            else:
                u=command(p,a)
                frames[-1].update({k:u[k] for k in ('mode','rates','targets')})
            t=len(frames)*DT
            assert abs(p.d.time-start-t)<1e-8
            frames.append(dict(body(s,ids,bars,t),energy=log.meter.snapshot()['batteryJ']))
            if first:assert frames[-1]['poses']==snap['poses']
        actual=simulate(scene,mode,capture)
        saved=record['runs'][mode]
        assert abs(actual['end']['joules']-saved['end']['joules'])<1e-7
        actual['end']['joules']=saved['end']['joules']
        assert json.loads(compact(actual))==saved,(scene['name'],mode)
        audit,dist=log.finish(plant,frames,saved)
        for k in ('mode','rates','targets'):frames[-1][k]=frames[-2][k]
        proof=dict(wheels=audit,brakeStart=(saved['brake'] or {}).get('t'))
        ok=stopped(record,mode,True) if split=='pair_stop' else saved['fast']
        tracks.append(dict(policy=mode,frames=frames,audit=proof,dist=dist,ok=ok,state=saved['state'],
                           actions=[dict(t=e['t']) for e in saved['actions']],end=saved['end'],reason=saved['reason']))
    assert all(a['railX']==b['railX'] for a,b in zip(*(t['frames'] for t in tracks)))
    return dict(name=scene['name'],base=env,tracks=tracks,split=split,film=film)

def choose():
    pool=[(key,row) for key in ('stress','test') for row in read(key)['rows']]
    jobs=[];used=set()
    for ref in ('vista','rule','direct','matched','sequence','distilled','mean','no_timing'):
        for left,right in [(True,True),(False,True),(True,False),(False,False)]:
            for key,row in pool:
                a,b=row['runs'][ref],row['runs']['kite']
                if (a['fast'],b['fast'])!=(left,right) or row['scene']['name'] in used:continue
                if left and right and len(b['actions'])<2:continue
                if ref=='no_timing' and a['actions']==b['actions']:continue
                used.add(row['scene']['name'])
                film=(ref=='vista' and (left or right)) or (ref in ('rule','direct','matched') and left!=right)
                jobs.append((key,row,ref,film))
                break
    rows=read('pair_stop')['rows']
    for ok in (True,False):
        r=next((r for r in rows if stopped(r,'kite',True)==ok),None)
        if r:jobs.append(('pair_stop',r,'vista',ok))
    return jobs

def write(out,bundle,rows):
    src,license_text,parts=bundle
    blob=[]
    index=[]
    for row in rows:
        compressed=archive(compact(row).encode())
        blob.append(compressed)
        index.append(dict(name=row['name'],ref=row['tracks'][0]['policy'],film=row['film'],
                      sha256=hashlib.sha256(compressed.encode()).hexdigest(),
                      tracks=[{k:t[k] for k in ('policy','state','ok','end','audit')} for t in row['tracks']]))
    shell=(HERE/'kite_replay.html').read_text()
    renderer=(HERE/'cedar_replay.html').read_text()
    renderer=renderer[renderer.index('<!-- __THREE_LICENSE__'):renderer.index('const screen=')]
    for key,value in [('__OEM__',renderer),('__THREE_LICENSE__',license_text),('__RENDER__',src),
                      ('__INDEX__',compact(index)),('__ROWS__',compact(blob))]:
        assert shell.count(key)==1
        shell=shell.replace(key,value)
    (out/'D1-Kite.html').write_text(shell)
    return dict(meshes=parts,mounts=22,pairs=index)

def main(out):
    check()
    bundle=assets();rows=[]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(make,[(bundle[2],item) for item in choose()]):
            rows.append(r);print(len(rows),r['name'],flush=True)
    check()
    save('replay',write(out,bundle,rows))

if __name__=='__main__':main(Path(sys.argv[1]))
