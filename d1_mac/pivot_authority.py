"""Post-lock command decomposition, distinct from closed-loop efficacy tests.

Take the first 32 ordinary and first 32 stress episodes unconditionally. Replay
alternative readouts on each measured prefix, not on alternative simulated states.
No modified request is ever injected into the running plant.
"""
from copy import copy
import hashlib,json,sys
import numpy as np
from .pivot_eval import check,read,save,actor,courses,simulate
from .pivot_policy import Pivot
from .pivot_value import unpack

N=32
CHANNELS=['lead_ticks','front_thigh_rad','rear_thigh_rad','front_knee_rad','rear_knee_rad',
          'front_rate_rad_s','rear_rate_rad_s','steering_rad_s']


def fingerprint(r):
    return hashlib.sha256(json.dumps(r,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()


def audit(scene):
    records=[]
    def setup(s,a,first):
        if not first:return
        original=a.correct
        engines={k:unpack(actor(k)['w']) for k in ('pivot','prior_motor','offset_motor')}
        optics={}
        def hook(pos,v,stage):
            prev=a.latent.copy()
            original(pos,v,stage)
            now=a.effects[-1]
            x=now['x']
            if now['visible']:optics.setdefault(a.anchor,x[23:31])
            # Fix the measured prefix, committed interval benefit, and phase.
            # Recompute just the current residual. Hidden state is unmodified
            # except when explicitly dropping the previous recurrent memory.
            def predict(mode):
                b=copy(a)
                b.effects=[]
                b.decision_log=[]
                b.model_p=engines.get(mode,engines['pivot'])
                b.latent=np.zeros_like(prev) if mode=='reset_hidden' else prev
                z=list(x)
                if mode=='hold_image' and now['visible']:z[23:31]=optics[a.anchor]
                b.features=lambda *args:z
                Pivot.correct(b,pos,v,stage)
                assert b.anchor==a.anchor and not b.decision_log
                return b.motor
            u=predict('pivot')
            assert np.array_equal(a.motor,u)
            hand=predict('prior_motor')
            static=predict('offset_motor')
            records.append([now['visible'],stage,dict(request=u,hand=hand,constant=static-hand,
                feedback=u-static,learned=u-hand,hidden=u-predict('reset_hidden'),
                optical=u-predict('hold_image'))])
        a.correct=hook
    result=simulate(scene,'pivot',setup)
    groups={}
    for key in ('all','visible','approach','load','recover','flight'):
        rows=[v for visible,phase,v in records if key=='all' or key==phase or key=='visible' and visible]
        if not rows:continue
        sub={}
        for m in rows[0]:
            values=np.array([r[m] for r in rows])
            sub[m]=dict(squares=np.sum(values**2,axis=0).tolist(),
                         changed=np.sum(abs(values)>1.e-5,axis=0).tolist(),
                         anyChange=int(np.sum(np.max(abs(values),axis=1)>1.e-5)))
        groups[key]=dict(n=len(rows),parts=sub)
    return dict(name=scene['name'],signature=fingerprint(result),groups=groups)


def aggregate(rows):
    result={}
    for k in ('all','visible','approach','load','recover','flight'):
        sub=[r['groups'][k] for r in rows if k in r['groups']]
        n=sum(r['n'] for r in sub)
        parts={}
        if not n:continue
        for name in sub[0]['parts']:
            g=[r['parts'][name] for r in sub]
            parts[name]=dict(anyChange=sum(p['anyChange'] for p in g),
                changed=np.sum([p['changed'] for p in g],axis=0).tolist(),
                rms=np.sqrt(np.sum([p['squares'] for p in g],axis=0)/n).tolist())
        result[k]=dict(n=n,parts=parts)
    return result


def verify():
    data=read('authority')
    assert data['lock']==read('lock') and len(data['rows'])==2*N
    originals={r['scene']['name']:fingerprint(r['runs']['pivot']) for split in ('test','stress')
               for r in read(split)['rows'][:N]}
    assert originals=={r['name']:r['signature'] for r in data['rows']}
    assert aggregate(data['rows'])==data['summary']
    print('Identical final outcomes and complete logged trajectories',len(originals))


if __name__=='__main__':
    check()
    if 'verify' in sys.argv:verify()
    else:
        rows=[]
        for split in ('test','stress'):
            for scene in list(courses(split))[:N]:
                rows.append(audit(scene))
                if not len(rows)%8:print(len(rows),rows[-1]['name'],flush=True)
        save('authority',dict(lock=read('lock'),order=CHANNELS,rows=rows,summary=aggregate(rows)))
    check()
