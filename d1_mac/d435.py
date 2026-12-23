"""Fixed D435 and adapter in MuJoCo. Rectified optical-Z depth in millimetres."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .atec_bridge import T_BODY_CAMERA, US, VS, body_camera_rotation

# /camera/depth/camera_info, not RGB or aligned depth. One actual D435, not
# a device-independent constant. https://github.com/realsenseai/realsense-ros/issues/2935
W, H = 640, 480
K = np.array([[385.240478515625, 0., 319.2182922363281],
              [0., 385.240478515625, 236.77352905273438], [0., 0., 1.]])
PITCH = 30.
R = body_camera_rotation(PITCH)
OPTICAL = 'd435_depth'
HARDWARE = Path(__file__).parent / 'hardware'
OLD = Path(__file__).parent / 'results/timing/timing.npz'
NEW = Path(__file__).parent / 'results/d435/timing.npz'


def fov():
    """Angles subtended by pixel boundaries, including off-centre principal point."""
    center = K[:2, 2]+.5
    f = K.diagonal()[:2]
    return np.degrees(np.arctan(center/f) + np.arctan(([W,H]-center)/f))


def xyz(v):
    return ' '.join(str(float(x)) for x in v)


def install(root):
    """Add the STEP-derived payload and collision proxies without changing DOFs."""
    base = root.find(".//body[@name='base_link']")
    adapter = ET.SubElement(base, 'body', name='d435_adapter')
    # Uniform aluminium, density 2700 kg/m^3. CAD mass properties in base axes.
    ET.SubElement(adapter, 'inertial', mass='.05466891569',
                  pos='.300181475 -.024595318 .096824494',
                  fullinertia='2.77088523e-5 .000139112588 .000160168627 -9.965887e-6 -1.881555e-5 -1.596104e-6')
    ET.SubElement(root.find('asset'), 'mesh', name='d435_plate', scale='.001 .001 .001',
                  file=str((HARDWARE/'adapter.stl').resolve()))
    ET.SubElement(adapter, 'geom', name='adapter_visual', type='mesh', mesh='d435_plate',
                  group='2', contype='0', conaffinity='0', density='0', rgba='.05 .57 .54 1')
    for name, pos, size, pitch in (
            ('plate', '.270 -.0275 .092', '.0355 .0355 .002', 0.),
            ('rib1', '.342 -.031 .1015', '.046 .002 .005', -.145),
            ('rib2', '.342 -.008 .1015', '.046 .002 .005', -.145),
            ('seat', '.38822 -.0175 .11113', '.0015 .028 .0075', np.radians(PITCH))):
        ET.SubElement(adapter, 'geom', name='adapter_'+name, type='box', pos=pos, size=size,
                      euler=xyz([0,pitch,0]), group='4', rgba='0 .48 .45 1')
    # Body's local X is optical forward. Camera axes in MuJoCo: +X right, +Y up, -Z forward.
    rig = ET.SubElement(adapter, 'body', name='d435', pos=xyz(T_BODY_CAMERA),
                        euler=xyz([0,np.radians(PITCH),0]))
    # Depth origin is 4.3 mm behind the bezel and 17.5 mm left of housing centre.
    # Exclude the camera's own box from rays, retain collisions and inertia.
    ET.SubElement(rig, 'geom', name='d435_case', type='box', mass='.075',
                  size='.012525 .045 .0125', pos='-.008225 -.0175 0', group='5',
                  rgba='.78 .82 .84 1')
    ET.SubElement(rig, 'geom', name='d435_window', type='box', mass='0',
                  size='.0001 .040 .0085', pos='.0043 -.0175 0', group='5',
                  contype='0', conaffinity='0', rgba='.03 .06 .08 1')
    # Principal points in MJCF are displacements of the image centre from the optical axis.
    ET.SubElement(rig, 'camera', name=OPTICAL, xyaxes='0 -1 0 0 0 1', resolution=f'{W} {H}',
                  sensorsize='.0064 .0048', focalpixel=xyz(K.diagonal()[:2]),
                  principalpixel=xyz((np.array([W,H])-1)/2-K[:2,2]))


class Depth:
    """Sparse training and full replay use the same calibrated rays, pose and Z16 encoding."""
    def __init__(self, full=False, *, columns=US):
        self.full = full
        self.columns = columns
        u, v = np.meshgrid(np.arange(W) if full else columns, np.arange(H) if full else VS)
        self.shape = u.shape
        # Local MuJoCo camera coordinates, at unit positive optical depth.
        rays = np.stack(((u-K[0,2])/K[0,0], (K[1,2]-v)/K[1,1], -np.ones_like(u)), -1).reshape(-1,3)
        self.cos = 1./np.linalg.norm(rays, axis=1)
        self.local = rays*self.cos[:,None]
        self.dist = np.empty(len(rays))
        self.hits = np.empty(len(rays),np.int32)
        self.groups = np.array([1,0,0,1,1,0],np.uint8)

    def read(self, model, data):
        cam = data.cam(OPTICAL)
        dirs = np.ascontiguousarray(np.einsum('ij,kj->ik', self.local, cam.xmat.reshape(3,3)))
        # Bounded blocks also work with MuJoCo's small default arena.
        for start in range(0, len(dirs), 8192):
            sl = slice(start,start+8192)
            mj.mj_multiRay(model,data,cam.xpos,dirs[sl].ravel(),self.groups,True,-1,
                           self.hits[sl],self.dist[sl],None,len(dirs[sl]),8.)
        z = np.rint(self.dist*self.cos*1000.)
        z[(z<180)|(z>5000)] = 0
        return z.reshape(self.shape).astype('<u2')

    def capture(self,p,origin,rotation):
        z = self.read(p.m,p.d)
        if self.full:
            z = z[np.ix_(VS, self.columns)]
        # Keep the calibrated sensor and local odometry in the same mount frame.
        camera = p.d.cam(OPTICAL)
        if not np.allclose(origin,camera.xpos,atol=1.e-8):
            raise ValueError('D435 mounting transform mismatch')
        return z.astype(float)/1000., None
