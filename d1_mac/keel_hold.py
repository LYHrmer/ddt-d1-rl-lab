"""Extra four seconds after a successful two-second stop. No state reset."""
from concurrent.futures import ProcessPoolExecutor
from .keel_trial import control
from .keel_eval import digest,simulate,read,save


def extend(row):
    scene=row['scene']
    old=row['runs']['keel']
    if not (old['brake'] and old['brake']['safe']):
        return dict(name=scene['name'],extended=False,held=False,state=old['state'])
    assert len(scene['sequence'])==1 and not scene.get('impulses')
    retained=[]
    def capture(s,a,first):
        if first:retained.extend((s,a))
    result=simulate(scene,'keel',capture)
    assert result==old
    s,a=retained
    audit=s.sensors.record.__self__
    assert a.braking==100 and a.veto and audit.braking
    x=float(s.p.d.qpos[0])
    state='held'
    for _ in range(200):
        # The latched stop consumes IMU and encoders even while at rest.
        fallen=s.advance(*control(a,s.est,None))
        if s.sensors.collision:
            state='collision'
            break
        if fallen:
            state='fallen'
            break
        if audit.rest<200:state='moved'
    return dict(name=scene['name'],extended=True,held=state=='held' and audit.margin>0,
                state=state,seconds=a.braking*.02,minGap=audit.margin,
                extraTravel=float(s.p.d.qpos[0])-x,rest=audit.rest*.002)


if __name__=='__main__':
    lock=read('lock')
    assert digest()==lock
    sets={}
    with ProcessPoolExecutor(3) as pool:
        for split in ('old_brake','brake'):
            rows=list(pool.map(extend,read(split)['rows']))
            sets[split]=rows
            print(split,len(rows),sum(r['extended'] for r in rows),sum(r['held'] for r in rows),flush=True)
    assert digest()==lock
    save('hold.json',dict(lock=lock,**sets))
