"""Same pilot stream, now timing the residual off the last pre-push optical update."""
from .lever_sweep import apply,ROOT,courses,simulate,Counter,ProcessPoolExecutor,json,time,np

BANK=[(0.,0,0,0,0,0,0),(1.,0,0,0,0,0,0),(2.,0,0,0,0,0,0),
      (1.5,.018,-.15,-.018,-.025,-7.,37),(1.4,-.025,-.12,-.02,-.03,-7.,36),
      (0.,0.,0.,0.,0.,-10.,34),(-.8,0,0,0,0,-6.,34),(2.8,.015,-.12,0.,0.,-6.,37)]

def trial(row):
    trials=[]
    for delay,*option in BANK:
        def trace(s,b,first):
            if not first:return
            update=b.update
            observe=b.observe
            def obs(*args):
                observe(*args)
                if b.start is not None and b.tick-b.start>=8 and b.phase<13:b.preload+=delay/.22
            b.observe=obs
            def command(*args):
                a,legs,steer=update(*args)
                if not b.veto:apply(b.phase,a,legs,option)
                return a,legs,steer
            b.update=command
        r=simulate(row,'span',trace)
        trials.append(dict(state=r['state'],fast=r['fast'],contacts=r['contacts'],end=r['end'],gap=r['bodyMin'],peak=r['peak'],reason=r['reason']))
    return dict(name=row['name'],runs=trials)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    t=time.time()
    with ProcessPoolExecutor(7) as pool:
        rows=[]
        for v in pool.map(trial,courses('pilot')):
            rows.append(v)
            if len(rows)%8==0:print(len(rows),round(time.time()-t,1),flush=True)
    (ROOT/'timing.json').write_text(json.dumps(dict(bank=BANK,rows=rows),allow_nan=False,separators=(',',':'))+'\n')
    for i,g in enumerate(zip(*(r['runs'] for r in rows))):
        pairs=[r['end']['joules']-b['runs'][0]['end']['joules'] for r,b in zip(g,rows) if r['fast'] and b['runs'][0]['fast']]
        print(i,Counter(r['state'] for r in g),Counter((r['contacts'][0][0],r['contacts'][0][1][0]) for r in g if r['contacts']),round(np.mean(pairs),1))
