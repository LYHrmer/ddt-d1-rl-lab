"""Post-seal local counterfactuals. They do not modify the plant or the real actor."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .forge_eval import check,actor,read,save,simulate
from .forge_policy import Forge
from .lever_trial import baseline
from .axis_sensor import encoders
from .axis_motor import servo
from .cedar_audit import reference
from .cedar_value import targets
from .step_env import SUBSTEPS,SERVO_STEPS

def audit(row):
    s=row['scene']
    net=actor('no_motor')
    twin=Forge(dict(baseline(),kite=net['base'],nova=net),s['speed'],'no_motor')
    raw=[]
    counts=np.zeros((4,16),dtype=np.int64)
    ticks=active=0
    def hook(world,a,first):
        if not first:return
        original=a.update
        decide=a.decide
        record=world.sensors.record
        end=None
        pulse=0
        new=queued=None
        def intervention(x,v,yaw,up):
            before=a.start
            decide(x,v,yaw,up)
            if before is None and a.start is not None and end is not None:
                # Local intervention with identical measured history, including
                # the same route GRU, but without the extra four responses.
                memory=a.memory2.copy()
                shift=float(a.shift_m)
                a.memory2.fill(0.)
                from .forge_policy import approach
                vector=approach(a,x)
                speed,tilt,rate=np.einsum('ij,j->i',a.predict,np.append(vector,prior[0]))
                reach=float(a.reach@vector)
                forecast=np.clip([speed,tilt,rate,(reach-.65)*3.],-1.6,1.6)
                d=float(np.clip(a.link@[1.,x[0],x[1],x[6],x[7],x[8],x[11],0.,0.],-.055,.055))
                d=float(np.clip(d+a.preview_gain@[1.,x[0],x[1],*forecast,0.,0.],-.055,.055))
                a.memory2[:]=memory
                raw.append([a.tick-end,float(np.linalg.norm(memory)),(shift-d)*1000.])
        prior=[0.]
        a.decide=intervention
        def command(*args):
            nonlocal end,new
            prior[0]=a.drive
            twin.last=a.last.copy()
            twin.lateral=a.lateral
            start=a.start
            actual=original(*args)
            other=twin.update(*args)
            assert a.start==twin.start and a.reason==twin.reason and a.stage==twin.stage
            if start is not None and a.start is None:
                end=a.tick
            new=(targets(actual),targets(other)) if a.stage=='gru' else None
            return actual
        a.update=command
        applied=real=other=peak=None
        def measure(p,cmd):
            nonlocal queued,applied,pulse,real,other,peak,active,ticks
            record(p,cmd)
            i=pulse%(SERVO_STEPS*SUBSTEPS)
            pulse+=1
            if i%SUBSTEPS:return
            if i==0:
                applied,queued=queued,new
                if new is not None:np.testing.assert_allclose(new[0].ravel(),p.io.last_clipped*p.scale,atol=1e-9,rtol=0)
                if applied is not None:
                    active+=1
                    x,y=applied
                    real,other=reference(x),reference(y)
                    peak=np.zeros(16)
                    counts[0]+=(abs(x-y)>1e-6).ravel()
            if applied is None:return
            bus=encoders(p.d.sensordata)
            u=p.d.ctrl.copy()
            if np.max(abs(u-servo(*real,bus,p.limits)))>1e-8:raise ValueError('servo')
            peak=np.maximum(peak,abs(u-servo(*other,bus,p.limits)))
            if i==(SERVO_STEPS-1)*SUBSTEPS:
                counts[1]+=peak>1e-6
                counts[2]+=peak>=.01*p.limits
                counts[3]+=peak>=.05*p.limits
                ticks+=int(np.any(peak>=.05*p.limits))
        world.sensors.record=measure
    result=simulate(s,'forge',hook)
    saved=row['runs']['forge']
    assert json.loads(json.dumps(result,default=lambda v:v.item()))==saved,s['name']
    return dict(name=s['name'],events=raw,counts=counts.tolist(),active=active,ticks=ticks)

def main():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    with ProcessPoolExecutor(2) as pool:
        out=[]
        for i,r in enumerate(pool.map(audit,rows)):
            out.append(r)
            if i%32==31:print(i+1,flush=True)
    values=np.array([v for r in out for v in r['events']])
    totals=dict(counts=np.sum([r['counts'] for r in out],axis=0).tolist(),active=sum(r['active'] for r in out),
        ticks=sum(r['ticks'] for r in out),n=len(values),absPercentiles=np.percentile(abs(values),[0,50,90,100],axis=0).tolist())
    check()
    save('authority',dict(totals=totals,rows=out))
    print(totals)

if __name__=='__main__':main()
