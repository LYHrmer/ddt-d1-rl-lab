"""Trace old and new decisions using the same full from-rest simulator as the scorecard."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
import math
from .grip_phase import Phase
from .grip_feedback import Feedback,room,ROOT
from .refine_feedback import TARGET,GUARDS,EXTRA
from .train_feedback import history,measure
from .select_phase import save


def record(c,controller):
    trace=[]
    class Recorder(controller):
        def step(self,body,speed,edges,delta,axle,force):
            u=super().step(body,speed,edges,delta,axle,force)
            valid=bool(self.braking>=.01 and body[0]>0. and self.coord_gain)
            f,r=room(self.applied_margin,self.contact_phase,self.slip_pair)
            item=dict(t=round(len(trace)*.02,2),cmd=float(body[0]),v=float(speed),
                      pitch=math.degrees(float(body[3])*.1),valid=valid,
                      risk=float(self.instability),active=bool(self.recovering),
                      capacity=float((f+r)*.5),front=float(f),rear=float(r),
                      changed=bool(max(abs(u-self.applied_margin))>1.e-9))
            if controller==Feedback:item['score']=float(self.score)
            trace.append(item)
            return u
    metrics,actor=measure(c,Recorder)
    return metrics,trace,actor


def compare(job):
    k,c=job
    previous,before,_=record(c,Phase)
    blind=c['batch']=='feedback'
    if previous!=c['previous' if blind else 'current']:raise ValueError('Phase did not reproduce '+k)
    current,after,agent=record(c,Feedback)
    if blind and current!=c['current']:raise ValueError('Feedback did not reproduce '+k)
    if agent.changes!=sum(t['changed'] for t in after):raise ValueError(k)
    return dict(name=k,previous=previous,current=current,before=before,after=after,
                entries=agent.entries,exits=agent.exits,forced_exits=agent.forced_exits,
                reentries=agent.reentries,changes=agent.changes,checks=agent.checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    source=history()
    order=TARGET[:2]+GUARDS+TARGET[2:]+EXTRA
    # One saved and one lost variable-grip run with the same switch counts.
    # These are for inspection only, after independent evaluation.
    for c in json.loads((ROOT/'blind.json').read_text())['rows']:
        if c['group']=='moving' and c['index'] in (14,24):
            label=f"新样本 V{c['index']}"
            order.append(label)
            source[label]=c
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(compare,[(k,source[k]) for k in order]))
    save(ROOT/'focus.json',dict(reference='b0ebefa',
        sha256=sha256((ROOT/'policy.json').read_bytes()).hexdigest(),rows=rows))
    for r in rows:
        print(r['name'],r['previous']['state'],r['current']['state'],r['current']['active_steps'],
              r['entries'],r['exits'],r['reentries'],r['changes'])
