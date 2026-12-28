"""Encoder forward kinematics at a fixed origin, independent of the course."""
from functools import lru_cache
import numpy as np
import mujoco as mj
from .step_env import scene,assets,R


@lru_cache(None)
def reference():
    m=scene(False)
    return m,assets.model_ids(m)


class Kinematics:
    def __init__(self):
        self.m,self.ids=reference()
        self.data=mj.MjData(self.m)
        self.jac=np.empty((3,self.m.nv))

    def measure(self,packet,orientation):
        d,m=self.data,self.m
        d.qpos[:3]=(0.,0.,.5)
        d.qpos[3:7]=orientation
        d.qpos[7:23]=packet.angle
        d.qvel[3:6]=packet.imu[3:6]
        d.qvel[6:22]=packet.rate
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        speeds=[]
        hubs=[]
        for w in self.ids.wheel_geoms:
            b=m.geom_bodyid[w]
            point=d.xpos[b]+d.xmat[b].reshape(3,3)@m.geom_pos[w]
            hubs.append(float(point[2]-.5+.3593))
            point[2]-=R
            mj.mj_jac(m,d,self.jac,None,point,b)
            speeds.append(-float(self.jac[0,3:]@d.qvel[3:]))
        axles=((speeds[0]+speeds[1])*.5,(speeds[2]+speeds[3])*.5)
        speeds.sort()
        return hubs,axles,(speeds[1]+speeds[2])*.5
