"""Causal local 2.5-D terrain from rectified optical Z, gravity and scalar odometry.

The short-course estimator assumes a fixed heading and negligible lateral slip.
Axes are forward and left. Unknown cells are NaN, never zero-height observations.
"""
import numpy as np

from .atec_bridge import T_BODY_CAMERA, US, VS
from .d435 import K, R

U = np.arange(0,640,8)
DX,DY = .025,.05
X = -.60+(np.arange(128)+.5)*DX
Y = -.50+(np.arange(20)+.5)*DY
SHAPE = len(X),len(Y)
MAX_AGE = 300
PREVIEW_COLS = np.searchsorted(U,US)
u,v = np.meshgrid(U,VS)
RAYS = np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)),axis=-1) @ R.T


def project(depth,gravity):
    """Back-project once at exposure time, levelling out roll and pitch."""
    from task_a.tools.d1g2_taska_depth import level_axes
    z = np.asarray(depth,float)
    if z.shape==(480,640):
        z = z[np.ix_(VS,U)]
    if z.shape!=RAYS.shape[:2]:
        raise ValueError('Expected optical Z in metres, 480x640 or 120x80')
    valid = np.isfinite(z)&(z>=.18)&(z<=5.)
    xyz = (T_BODY_CAMERA+RAYS*np.where(valid,z,0.)[:,:,None]) @ level_axes(np.asarray(gravity))
    x,y,h = xyz.transpose(2,0,1)
    valid &= (x>.52)&(x<2.60)&(h>-.95)&(h<-.08)
    return x,y,h,valid


def faces(x,y,h,valid):
    """Preserve sub-cell positions of vertical returns for the old gait prior.

    No nominal riser height, count or pitch. Do not infer an edge across a hole.
    Nonvertical slopes and drops are still represented by the full height grid.
    """
    ok = valid & (np.abs(y)<.47)
    rows,cols = np.nonzero(ok[1:] & ok[:-1] & (np.abs(np.diff(x,axis=0))<.003)
                            & (np.diff(h,axis=0)<-.002))
    if rows.size<5:
        return []
    pos = .5*(x[rows,cols]+x[rows+1,cols])
    order = np.argsort(pos)
    found = []
    for ids in np.split(order,np.flatnonzero(np.diff(pos[order])>.024)+1):
        if np.unique(cols[ids]).size<5 or np.ptp(pos[ids])>.034:
            continue
        edge = float(np.median(pos[ids]))
        left = ok & (x<edge-.009)&(x>edge-.17)
        right = ok & (x>edge+.009)&(x<edge+.17)
        both = (left.sum(0)>=2)&(right.sum(0)>=2)
        if both.sum()<5:
            continue
        before,after = h[left&both],h[right&both]
        if max(np.ptp(before),np.ptp(after))>.008:
            continue
        lo,hi = np.median(before),np.median(after)
        inside = ok & (np.abs(x-edge)<.018)&(h>lo+.003)&(h<hi-.003)
        if hi-lo>.012 and (inside.sum(0)>=2).sum()>=5:
            found.append((edge,float(hi-lo)))
    return found


def cells(cloud,offset):
    """One vote per visible horizontal cell per frame. Discard vertical walls."""
    x,y,h,valid = cloud
    ok = valid & (np.abs(y)<.50)
    i = np.floor((x[ok]+offset+.6)/DX).astype(int)
    j = np.floor((y[ok]+.50)/DY).astype(int)
    k = i*SHAPE[1]+j
    good = (i>=0)&(i<SHAPE[0])&(j>=0)&(j<SHAPE[1])
    k,z = k[good],h[ok][good]
    n = np.bincount(k,minlength=X.size*Y.size)
    low = np.full(n.shape,np.inf)
    high = np.full(n.shape,-np.inf)
    np.minimum.at(low,k,z)
    np.maximum.at(high,k,z)
    # A riser cutting through a cell must not look like a fictitious half-step.
    ids = np.flatnonzero((n>0)&(high-low<=.014))
    heights = np.bincount(k,z,minlength=n.size)[ids]/n[ids]
    return ids,heights


class ElevationMap:
    detect = staticmethod(faces)

    def __init__(self):
        self.last_tick = -1
        self.travel = self.last_v = 0.
        self.station = 0
        self.clear()

    def clear(self):
        self.z = np.full(SHAPE,np.nan)
        self.stamp = np.full(SHAPE,-10000,dtype=np.int32)
        self.count = np.zeros(SHAPE,dtype=np.uint8)
        self.tracks = []
        self.pending = None

    def _shift(self,station):
        delta = station-self.station
        if not delta:
            return
        self.station = station
        for name,fill in (('z',np.nan),('count',0),('stamp',-10000)):
            a = np.roll(getattr(self,name),-delta,axis=0)
            a[slice(-delta,None) if delta>0 else slice(None,-delta)] = fill
            setattr(self,name,a)

    def _fuse(self,at,travel,cloud):
        x,y,h,valid = cloud
        ids,raw = cells(cloud,travel-self.station*DX)
        if not len(ids):
            return
        z,count,stamp = self.z.ravel(),self.count.ravel(),self.stamp.ravel()
        overlap = np.isfinite(z[ids])
        # A robust vertical offset from common surfaces, without world z or IMU drift.
        if overlap.sum()>=8:
            differences = z[ids[overlap]]-raw[overlap]
            shift = np.median(differences)
        else:
            # No reliable overlap to register different height datums.
            if np.any(count):
                z.fill(np.nan)
                count.fill(0)
                stamp.fill(-10000)
            shift = 0.
        incoming = raw+shift
        old = z[ids]
        consistent = np.isfinite(old)&(np.abs(old-incoming)<.025)
        n = np.where(consistent,np.minimum(count[ids],4),0)
        z[ids] = (np.where(consistent,old,0.)*n+incoming)/(n+1)
        count[ids] = n+1
        stamp[ids] = at
        for distance,rise in self.detect(x,y,h,valid):
            pos = travel+distance
            matches = [t for t in self.tracks if t[2]!=at and abs(t[0]-pos)<.085 and abs(t[1]-rise)<.01]
            if matches:
                t = min(matches,key=lambda t:abs(t[0]-pos))
                t[:] = [.35*t[0]+.65*pos,.5*(rise+t[1]),at,t[3]+1]
            else:
                self.tracks.append([pos,rise,at,1])

    def update(self,tick,velocity,gravity,depth=None):
        if tick!=self.last_tick+1 or not np.isfinite(velocity):
            raise ValueError('Expected consecutive 20 ms ticks and finite speed')
        if depth is not None and tick%5:
            raise ValueError('Camera rate is 10 Hz')
        # Reject a malformed packet before advancing the clock or moving the grid.
        cloud = project(depth,gravity) if depth is not None else None
        if tick:
            self.travel += .01*(velocity+self.last_v)
        self.last_tick,self.last_v = tick,velocity
        self._shift(round(self.travel/DX))
        stale = (self.count>0)&(tick-self.stamp>MAX_AGE)
        self.z[stale] = np.nan
        self.count[stale] = 0
        self.tracks = [t for t in self.tracks if -.38<=t[0]-self.travel<=2.75
                       and tick-t[2]<=(MAX_AGE if t[3]>=2 else 12)]
        if self.pending is not None and tick>=self.pending[0]+2:
            self._fuse(*self.pending)
            self.pending = None
        if cloud is not None:
            self.pending = tick,self.travel,cloud
        return sorted((float(p-self.travel),float(h)) for p,h,_,n in self.tracks if n>=2)

    def grid(self):
        """Height (m), support confidence [0,1], time since exposure (s).

        X is the nominal longitudinal centre. Its rolling-grid quantization is
        at most half a cell. The controller compensates that residual when sampling.
        """
        age = (self.last_tick-self.stamp)*.02
        age[self.count==0] = np.inf
        confidence = np.minimum(1.,self.count*.5)*np.maximum(0.,1.-age/6.02)
        return self.z.copy(),confidence,age
