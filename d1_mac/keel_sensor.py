"""Causal gyro drift correction from a locally level support plane.

Only the calibrated Axis packet and optical-Z samples are consumed. A
conservative rolling constraint anchors the horizontal velocity when all
four wheels agree and the joints are quiet. No contact labels are used.
"""
import math
import numpy as np
from .axis_sensor import Estimator as Inertial, DT, sample, encoders, install
from .axis_vision import MOUNT, detect, _ROI, T_BODY_CAMERA


# Calibrated rays in body coordinates. Keep spatial diversity across lanes.
ROWS=slice(145,465,5)
RAYS=(_ROI[:,ROWS]@MOUNT.T).reshape(-1,3)


def plane(depth,rotation):
    """Robust plane slopes in estimated horizontal axes, or no measurement."""
    p=RAYS*depth[:,ROWS].reshape(-1,1)+T_BODY_CAMERA
    x,y,z=(p@rotation.T).T
    good=(z>-.62)&(z<-.34)&(x>.55)&(x<2.6)
    if good.sum()<145:return None
    m=good & (abs(z-np.median(z[good]))<.004)
    for radius in (.00085,.00075):
        n=m.sum()
        if n<130 or n < good.sum()*.53:return None
        a,b,c=x[m],y[m],z[m]
        cx,cy,cz=a.mean(),b.mean(),c.mean()
        a,b,c=a-cx,b-cy,c-cz
        xx,yy,xy,xz,yz=a@a,b@b,a@b,a@c,b@c
        det=xx*yy-xy*xy
        if det<.00022*n*n:return None
        u=(xz*yy-yz*xy)/det
        v=(yz*xx-xz*xy)/det
        m=good & (abs(z-cz-(x-cx)*u-(y-cy)*v)<radius)
    if m.sum()<.53*good.sum() or abs(u)>.006 or abs(v)>.006:return None
    return np.array([-v,u,0.])


def exp(w):
    x,y,z=w
    a=math.sqrt(x*x+y*y+z*z)
    if not a:return np.eye(3)
    s=math.sin(a)/a
    c=2*(math.sin(a*.5)/a)**2
    return np.array(((1-c*(y*y+z*z),c*x*y-s*z,c*x*z+s*y),
                     (c*x*y+s*z,1-c*(x*x+z*z),c*y*z-s*x),
                     (c*x*z-s*y,c*y*z+s*x,1-c*(x*x+y*y))))


class Estimator(Inertial):
    def __init__(self,seed=1):
        super().__init__(seed)
        self.bias=np.zeros(3)
        self.fixes=self.rolls=self.last_fix=0
        self.previous_speed=0.
        self.idle_count=0

    def integrate(self,packet):
        a,g,q,v=packet
        # While stationary use encoder consensus for a zero-yaw-rate update.
        # Absolute heading is not observed by a horizontal plane.
        if abs(g[2])<.004 and abs(v[3::4]).max()<.17 and abs(g[0])<.01:
            self.idle_count+=1
            self.bias[2]+=(g[2]-self.bias[2])/min(100,self.idle_count)
        super().integrate((a,(g[0]-self.bias[0],g[1]-self.bias[1],g[2]-self.bias[2]),q,v))
        if self.count%10:return
        speed=self.speed
        acceleration=abs(speed-self.previous_speed)
        self.previous_speed=speed
        if acceleration>.008 or abs(self.gyro).max()>.045:return
        if abs(v.reshape(4,4)[:,:3]).max()>.034:return
        # Near-level sagittal kinematics at the wheel rim. Two 250 mm
        # links and an 87 mm radius from the D1 assembly.
        lower=.087+.25*np.cos(q[1::4]+q[2::4])
        height=lower+.25*np.cos(q[1::4])
        w=.087*v[3::4]+height*(v[1::4]+self.gyro[1])+lower*v[2::4]
        if np.ptp(w)>.09:return
        delta=float(w.mean())-speed
        if abs(delta)>.115:return
        x,y=self.rot[0],self.rot[3]
        lateral=x*self.velocity[1]-y*self.velocity[0]
        if abs(lateral)>.08:return
        self.velocity[0]+=.067*delta*x+.035*lateral*y
        self.velocity[1]+=.067*delta*y-.035*lateral*x
        self.rolls+=1

    def correct_depth(self,depth):
        if abs(self.gyro).max()>.5:return depth
        r=self.rot.reshape(3,3)
        # Euler sensor packet is one substep older than the camera.
        innovation=plane(depth,r@exp(self.gyro*DT))
        if innovation is None:return depth
        elapsed=max(.060,(self.count-self.last_fix)*DT)
        self.last_fix=self.count
        self.fixes+=1
        b=r.T@innovation
        self.bias[:2]=np.clip(self.bias[:2]-.092*b[:2]/elapsed,-.008,.008)
        self.rot=(exp(.56*innovation)@r).ravel()
        return depth

    def observe(self,read_depth):
        depth=self.correct_depth(read_depth(_ROI))
        return detect(lambda rays:depth if rays is _ROI else read_depth(rays),self.rot)
