"""Post-test diagnostics only. The probe reads truth after the action is returned."""
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
import mujoco as mj
from .pulse_eval import read,simulate,digest,save
from .pulse_moving import evaluate,position


def check(g):
    scene=g['scene']
    moving='motion' in scene
    samples=[]
    starts=[]
    veto=[]
    def install(s,actor,first):
        if not first:return
        p=s.p
        update=actor.update
        shadow=mj.MjData(p.m)
        def watch(view,pos,v,rot,gyro,q,rate):
            prior=actor.tick
            action=update(view,pos,v,rot,gyro,q,rate)
            if actor.veto:
                veto.append(dict(t=prior*.02,verified=actor.verified,seen=len(actor.seen),view=view,
                                 heading=math.atan2(rot[3],rot[0]),up=float(rot[8]),speedError=v-actor.goal,
                                 late=max(1.08,v*actor.horizon(v))-(actor.centre-pos) if len(actor.seen)>=3 else None))
            elif actor.phase>=0:
                if actor.phase==0:
                    starts.append(dict(t=prior*.02,target=actor.centre))
                shadow.qpos[:]=p.d.qpos
                mj.mj_fwdPosition(p.m,shadow)
                truth=shadow.subtree_com[p.b]-shadow.geom_xpos[p.w].mean(axis=0)
                samples.append((actor.com[:2]-truth[:2])*1000)
            return action
        actor.update=watch
    r=(evaluate if moving else simulate)(scene,'pulse',install)
    assert r==g['runs']['pulse']
    if moving and starts:
        a=starts[0]
        # Report the barrier displacement after 0.50 s regardless of contact time.
        a['shiftHalfSecond']=position(scene['motion'],a['t']+.5)-position(scene['motion'],a['t'])
    err=np.abs(np.array(samples).reshape(-1,2))
    return dict(name=scene['name'],state=r['state'],starts=starts,veto=veto,frames=len(err),
                totalAbsMM=err.sum(0).tolist(),maxAbsMM=err.max(0,initial=0).tolist())


if __name__=='__main__':
    assert digest()==read('lock')
    groups=[g for name in ('test','stress','moving') for g in read(name)['rows']]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(check,groups))
    assert digest()==read('lock')
    save('audit.json',dict(lock=digest(),rows=rows))
    print('frames',sum(g['frames'] for g in rows))
    print('mean abs mm',np.sum([g['totalAbsMM'] for g in rows],0)/sum(g['frames'] for g in rows))
    print('max abs mm',np.max([g['maxAbsMM'] for g in rows],0))
    for g in rows:
        if g['state']!='finish':print(g['name'],g['state'],g['veto'] or g['starts'][-1:])
