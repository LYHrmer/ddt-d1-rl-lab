"""Single-exposure D435 measurements for the straight obstacle approach.

A gravity-level floor and a transverse, flat-topped obstacle crossing the
centre of the frame are assumed. Positions are metres forward and left of
the body. A clipped width is a lower bound. This is an ideal ray/Z16 sensor,
without stereo correspondence failures or a real camera's edge noise.
"""
import math

import mujoco as mj
import numpy as np

from .d435 import K, W, H, T_BODY_CAMERA

_GROUPS = np.array([1,0,0,1,1,0], dtype=np.uint8)
# Every row in the central ROI, including the left and right landing lanes.
_COLUMNS = np.array([320,300,340,280,360,250,390,215,425])


def _rays(u, v):
    u,v = np.broadcast_arrays(u,v)
    return np.stack((np.ones_like(u), (K[0,2]-u)/K[0,0], (K[1,2]-v)/K[1,1]),axis=-1)


_ROI = _rays(_COLUMNS[:,None], np.arange(H))


def _expose(p, origin, rotation, rays):
    """Return optical depths only. MuJoCo hit indices are discarded."""
    flat = rays.reshape(-1,3)
    length = np.linalg.norm(flat,axis=1)
    directions = np.ascontiguousarray(np.einsum('ij,kj->ik',flat/length[:,None],rotation))
    ranges = np.empty(len(flat))
    ids = np.empty(len(flat),dtype=np.int32)
    mj.mj_multiRay(p.m,p.d,origin,directions.ravel(),_GROUPS,True,-1,
                   ids,ranges,None,len(flat),8.)
    z = np.floor(1000*ranges/length+.5)/1000
    z[(z<.18)|(z>5.)] = np.nan
    return z.reshape(rays.shape[:-1])


def _landing(points, floor, back):
    # The near edge can be in shadow. Require observed floor in both wheel
    # lanes across the touchdown and rollout area, even for a low obstacle.
    x,y,z = points.reshape(-1,3).T
    ahead = x-back
    h = z-floor
    if np.any((ahead>.012)&(ahead<1.5)&(np.abs(y)<.42)&(np.abs(h)>.006)):
        return 'blocked'
    for side in (-1,1):
        lane = (side*y>.11)&(side*y<.41)&(np.abs(h)<.003)
        for start in (.45,.70,.95,1.20):
            if not np.any(lane & (ahead>=start) & (ahead<start+.25)):
                return 'unknown'
    return 'clear'


def jump_vision(p, *, transverse=False):
    """Measure a low obstruction in a Plant's live D435 view, or return None."""
    camera = p.d.body('d435')
    rotation = camera.xmat.reshape(3,3)
    body = p.d.xmat[p.b].reshape(3,3)
    yaw = math.atan2(body[1,0],body[0,0])
    c,s = math.cos(yaw),math.sin(yaw)
    level = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    mount = level @ body @ T_BODY_CAMERA
    axes = level @ rotation

    def sample(rays):
        depth = _expose(p,camera.xpos,rotation,rays)
        return mount + np.einsum('...j,kj->...k',rays,axes)*depth[...,None]

    points = sample(_ROI)
    z = points[...,2]
    ground = z[(z>-.60)&(z<-.37)]
    if len(ground)<80:
        return None
    floor = float(np.median(ground))
    x,_,z = points[0].T
    raised = (z>floor+.003)&(x>.64)&(x<3.65)
    rows = np.flatnonzero(raised)
    if not len(rows):
        return None
    # Trace the nearest connected return from bottom to top. Including
    # the floor break would mix the first top with a second, higher wall.
    bottom = top = int(rows[-1])
    while top and raised[top-1] and abs(x[top-1]-x[top])<.065:
        top -= 1
    if bottom-top<1 or top==0:
        return None
    front = float(np.median(x[bottom-1:bottom+1]))
    peak = float(z[top:bottom+1].max())
    if z[bottom] > peak-.002:  # front edge below the field of view
        return None
    # The last top pixel and its neighbour bracket the back edge. Intersect
    # their half-pixel boundary with the measured horizontal top plane.
    edge = axes @ _rays(320,top-.5)
    if edge[2]>=0:
        return None
    back = mount[0]+(peak-mount[2])*edge[0]/edge[2]
    if not front<back<front+1.:
        return None

    # One dense horizontal scanline on the front face refines the footprint.
    face = np.flatnonzero(np.abs(x[top:bottom+1]-front)<.002)+top
    if not len(face):
        return None
    row = int(face[len(face)//2])
    line = sample(_rays(np.arange(W),row))
    # On a transverse lane, deskew the face and landing samples in the
    # longitudinal direction using the measured heading, not a rail pose.
    slope = s/c if transverse and abs(c)>.98 else 0.
    same = (np.abs(line[:,0]-slope*line[:,1]-front)<.004)&(line[:,2]>floor+.002)
    if transverse and peak-floor<.03:
        # The 15 mm strip is only a few pixels tall. Roll and perspective
        # shift the face vertically along its span. Reacquire adjacent rows.
        u = np.arange(W)
        for offset in (-1,1,-2,2,-3,3):
            if not 0<=row+offset<H:
                continue
            more = sample(_rays(u,row+offset))
            found = (~same & (np.abs(more[:,0]-slope*more[:,1]-front)<.004)
                     & (more[:,2]>floor+.002))
            line[found] = more[found]
            same |= found
    if slope:
        points[...,0] -= slope*points[...,1]
    left = right = 320
    while left and same[left-1]:
        left -= 1
    while right<W-1 and same[right+1]:
        right += 1
    if right-left<10:
        return None
    high,low = line[left,1],line[right,1]
    width = (high-low)*(right-left+1)/(right-left)
    def mm(a):
        return math.floor(a*1000+.5)/1000
    return dict(front=mm(front),distance=mm((front+back)/2),height=mm(peak-floor),
                depth=mm(back-front),width=mm(width),lateral=mm((high+low)/2),
                clipped=left==0 or right==W-1,landing=_landing(points,floor,back))
