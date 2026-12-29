"""Read-only reward accounting. Distances are never supplied to the actor."""
import mujoco as mj


class WheelReturns:
    def __init__(self,s):
        original=s.sensors.record
        audit=original.__self__
        self.values=[[.4,.4] for _ in audit.ids]

        def record(p,cmd):
            original(p,cmd)
            j=audit.j
            bar=audit.ids[j]
            if abs(p.d.qpos[0]-p.d.geom_xpos[bar,0])<.88:
                gaps=self.values[j]
                for k,part in enumerate(p.w):
                    gaps[k//2]=min(gaps[k//2],float(mj.mj_geomDistance(p.m,p.d,part,bar,.4,None)))
        s.sensors.record=record

    def labels(self,r):
        result=[]
        for i,gaps in enumerate(self.values):
            complete=r['state']=='finish' or r['end']['x']>0 and i+1<len(r['actions'])
            row=[]
            for j,x in enumerate(gaps):
                hit=any(k==i and part.startswith('FR'[j]) for k,part in r['contacts'])
                row.append(0. if hit else min(.14,max(0.,x)) if complete or x<.012 else None)
            result.append(row)
        return result
