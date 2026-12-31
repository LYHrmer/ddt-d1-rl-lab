"""Offline OEM D1 side-by-side review, reconstructed only from sealed runs."""
from pathlib import Path
import sys,json,hashlib
import mujoco as mj
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .axis_replay import DT,body,command
from .prism_replay import LimbLog
from .p0_replay import assets,archive,compact
from .forge_eval import simulate,read,check
from .forge_data import save
from .span_review import missed
from .cedar_audit import ContactClock
from .span_stop import stopped

HERE=Path(__file__).parent

def make(job,simulate=simulate,candidate='forge'):
    parts,(split,record,ref,film)=job
    scene=record['scene']
    env=None
    tracks=[]
    for mode in (ref,candidate):
        frames=[];bars=[]
        ids=log=plant=start=meter=None
        def capture(s,a,first):
            nonlocal env,ids,log,plant,start,meter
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
                meter=ContactClock(s)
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
                           actions=[dict(t=e['t'],lift=None if not span else span[0]*.002) for
                                    e,span in zip(saved['actions'],meter.summary(saved['actions']))],end=saved['end'],reason=saved['reason']))
    assert all(a['railX']==b['railX'] for a,b in zip(*(t['frames'] for t in tracks)))
    r=record['runs'][candidate]
    hit=r['contacts'][0][1] if r['contacts'] else ''
    label='通过' if tracks[1]['ok'] else ('漏跳碰撞' if missed(r) else
        ('前足碰撞' if hit.startswith('F') else '后小腿碰撞' if hit.endswith('calf') else '后足碰撞')
        if hit else dict(fallen='翻倒',veto='保护中止').get(r['state'],r['state']))
    return dict(name=scene['name'],base=env,tracks=tracks,split=split,film=film,label=label,goal=scene['speed'])

def choose():
    pool=[(key,row) for key in ('stress','test') for row in read(key)['rows']]
    jobs=[];used=set()
    for ref in ('echo','direct','rule','no_carry','no_motor','no_power','no_drive','no_memory',
                'no_timing','fixed_lead','mean','matched','nova','no_forecast','flat_speed',
                'old_readout','late_motor','first_stage','decoder','apex','timeout_exit','seed0','seed1','seed2','wheel0','wheel1','wheel2'):
        for left,right in [(False,True),(True,False),(True,True),(False,False)]:
            # Include both directions of change and common failures.
            for key,row in pool:
                a,b=row['runs'][ref],row['runs']['forge']
                if (a['fast'],b['fast'])!=(left,right) or row['scene']['name'] in used:continue
                if left and right and len(b['actions'])<2:continue
                if ref in ('no_carry','no_memory') and a['end']==b['end']:continue
                used.add(row['scene']['name'])
                film=(ref=='echo') or (ref in ('direct','no_carry','no_motor') and left!=right)
                jobs.append((key,row,ref,film))
                break
    rows=read('pair_stop')['rows']
    for ok in (True,False):
        r=next((r for r in rows if stopped(r,'forge',True)==ok),None)
        if r:jobs.append(('pair_stop',r,'echo',ok))
    # Include every independent candidate failure. Selection for the video
    # is separate so the complete interactive review stays navigable.
    included={r['scene']['name'] for _,r,_,_ in jobs}
    for split,row in [*pool,*(('pair_stop',r) for r in rows)]:
        goal=stopped(row,'forge',True) if split=='pair_stop' else row['runs']['forge']['fast']
        if not goal and row['scene']['name'] not in included:
            jobs.append((split,row,'echo',False))
    return jobs

def write(out,bundle,rows):
    src,license_text,parts=bundle
    blob=[]
    index=[]
    for row in rows:
        compressed=archive(compact(row).encode())
        blob.append(compressed)
        index.append(dict(name=row['name'],label=row['label'],goal=row['goal'],ref=row['tracks'][0]['policy'],film=row['film'],
                      sha256=hashlib.sha256(compressed.encode()).hexdigest(),
                      tracks=[{k:t[k] for k in ('policy','state','ok','end','audit')} for t in row['tracks']]))
    shell=(HERE/'forge_replay.html').read_text()
    renderer=(HERE/'cedar_replay.html').read_text()
    renderer=renderer[renderer.index('<!-- __THREE_LICENSE__'):renderer.index('const screen=')]
    for key,value in [('__OEM__',renderer),('__THREE_LICENSE__',license_text),('__RENDER__',src),
                      ('__INDEX__',compact(index)),('__ROWS__',compact(blob))]:
        assert shell.count(key)==1
        shell=shell.replace(key,value)
    (out/'D1-Forge.html').write_text(shell)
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
