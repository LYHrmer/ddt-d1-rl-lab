"""Read-only 500 Hz segment rewards, downstream of the contact audit."""
import mujoco as mj


class BodyReturns:
    def __init__(self,s):
        original=s.sensors.record
        audit=original.__self__
        m=s.p.m
        calf=[i for i in audit.parts if m.body(m.geom_bodyid[i]).name.endswith('_calf')]
        parts=[*s.p.w,*calf]
        assert [m.body(m.geom_bodyid[i]).name for i in parts]==[
            side+'_'+part for part in ('foot','calf') for side in ('FL','FR','RL','RR')]
        self.values=[[.4]*4 for _ in audit.ids]

        def record(p,cmd):
            original(p,cmd)
            j=audit.j
            bar=audit.ids[j]
            if abs(p.d.qpos[0]-p.d.geom_xpos[bar,0])<.88:
                gaps=self.values[j]
                for k,part in enumerate(parts):
                    gaps[k//2]=min(gaps[k//2],float(mj.mj_geomDistance(p.m,p.d,part,bar,.4,None)))
        s.sensors.record=record
