"""Calibrated Z16 perception. Keep ray generation outside reconstruction."""
import math
import numpy as np
from .jump_vision import _expose, _ROI, _rays, _landing
from .d435 import T_BODY_CAMERA, W, H

# _rays is expressed in the x-forward, y-left, z-up optical housing.
MOUNT = np.array(((math.sqrt(.75),0.,.5),(0.,1.,0.),(-.5,0.,math.sqrt(.75))))


def observe(p, rot):
    """Sensor backend only. The scene determines optical depth like a camera."""
    camera = p.d.body('d435')
    def read_depth(rays):
        return _expose(p,camera.xpos,camera.xmat.reshape(3,3),rays)
    return detect(read_depth,rot)


def detect(read_depth,rot):
    """Transverse obstacle detector. Inputs are millimetre-Z samples and IMU attitude.

    Uses a lazy pixel reader within one exposure so the CPU can query only
    the scanlines required by the detector. No world, camera pose or hit IDs
    are required to run this function on recorded sensor data.
    """
    transverse = True
    body = rot.reshape(3,3)
    yaw = math.atan2(body[1,0],body[0,0])
    c,s = math.cos(yaw),math.sin(yaw)
    level = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    mount = level @ body @ T_BODY_CAMERA
    axes = level @ body @ MOUNT

    def sample(rays):
        depth = read_depth(rays)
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
