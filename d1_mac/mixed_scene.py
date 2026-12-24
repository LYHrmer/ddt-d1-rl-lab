"""Straight test courses, ideal IMU and camera packets for the D1 CPU model."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from d1_gpu_lab import assets
from .step_env import Plant, R
from .atec_bridge import T_BODY_CAMERA, Camera


@dataclass
class Course:
    model: mj.MjModel
    profile: list
    edges: list
    d435: bool = False

    def ground(self,x):
        return np.interp(x,*zip(*self.profile))


def course(kind, seed=100, grade=4., offset=0., count=4, *, d435=False, stair_geometry=None, approach=None):
    """Physical geometry and reference data for rendering and scoring only."""
    if kind not in ('mixed','stairs','plain','single','flat'):
        raise ValueError(kind)
    if stair_geometry is not None:
        rises, treads = stair_geometry
        if (kind not in ('stairs','mixed') or count<1 or len(rises)!=count or len(treads)!=count-1 or
                any(not np.isfinite(v) or v<=0. for v in (*rises,*treads)) or
                (6.30 if kind=='mixed' else 2.)+offset+sum(treads)>=20.):
            raise ValueError('Expected positive risers with one fewer intervening treads')
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos', '0 0 -1')
    # Restore just the trunk accelerometer removed by the lightweight model.
    ET.SubElement(ET.SubElement(root,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
    profile = [(-3.,0.)]
    if approach is not None:
        # Optional measured or generated longitudinal profile before the stairs.
        points = np.asarray(approach,dtype=float)
        if (kind not in ('plain','mixed') or points.ndim!=2 or points.shape[1]!=2
                or len(points)<2 or not np.isfinite(points).all()
                or np.any(np.diff(points[:,0])<=0.) or points[0,0]<=0.
                or points[-1,0]>=min(20.,6.30+offset)
                or points[0,1]!=0. or points[-1,1]!=0.):
            raise ValueError('Expected ordered, finite approach panels returning to level')
        profile.extend(map(tuple,points))
    elif kind in ('mixed','plain'):
        rng = np.random.default_rng(seed)
        profile.extend(zip(np.linspace(.95,1.95,11),np.r_[0.,rng.uniform(.002,.018,9),0.]))
        h = float(np.tan(np.deg2rad(grade)))
        profile.extend([(2.35,0.),(3.35,h),(3.75,h),(4.75,0.)])
    profile.append((20.,0.))
    if kind=='flat':
        # Preserve the original near panel and its contact coordinates.
        profile.append((70.,0.))
    for i,((x,z),(x1,z1)) in enumerate(zip(profile,profile[1:])):
        assets._panel(world,f'ground_{i}',0.,x,x1,z,z1)
    edges = []
    if kind not in ('plain','flat'):
        base_x = (6.30 if kind=='mixed' else 2.0)+offset
        num = count if kind=='stairs' or stair_geometry is not None else 1
        rise = .05 if kind=='stairs' else .04
        profile.pop()
        for i in range(num):
            x,z = base_x+.30*i,(i+1)*rise
            end = x+.30 if i+1<num else 20.
            base = i*rise
            if stair_geometry is not None:
                x = base_x+sum(treads[:i])
                end = base_x+sum(treads[:i+1]) if i+1<num else 20.
                base,z = sum(rises[:i]),sum(rises[:i+1])
            edges.append((x,z))
            profile.extend([(x,base),(x,z)])
            ET.SubElement(world,'geom',type='box',name=f'platform_{i}',group='0',
                          pos=f'{(x+end)/2} 0 {z/2}',size=f'{(end-x)/2} 1.65 {z/2}')
        profile.append((20.,z))
    if d435:
        from .d435 import install
        install(root)
    return Course(mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),profile,edges,d435)


class Sensors:
    """Ideal, initially stationary, horizontal inertial speed for short blind intervals."""
    def __init__(self, audit=None, d435=False, *, elevation=False):
        self.audit = audit
        self.speed = 0.
        self.d435 = d435
        if d435:
            from .d435 import Depth
            if elevation:
                from .elevation import U
                self.camera = Depth(columns=U)
            else:
                self.camera = Depth()
        else:
            self.camera = Camera()

    def record(self, p, action):
        # mj_step leaves these two readings at the same pre-integration time.
        self.speed += (p.d.xmat[p.b,:3] @ p.d.sensordata[:3])*.002
        if self.audit is not None:
            self.audit.record(p,action)

    def depth(self,p,save=False):
        if p.tick%5:
            return None,None
        rot = p.d.xmat[p.b].reshape(3,3)
        origin = p.d.xpos[p.b]+rot@T_BODY_CAMERA
        packet,dirs = self.camera.capture(p,origin,rot)
        points = None
        if save and self.d435:
            from .d435 import K, R, US
            from .atec_bridge import pixels
            valid = packet > 0
            if np.array_equal(self.camera.columns, US):
                rays = np.einsum("ij,kj->ik",pixels(K)[valid],rot @ R)
            else:
                from .elevation import RAYS
                rays = np.einsum("ij,kj->ik",RAYS[valid],rot)
            points = (origin+rays*packet[valid,None]).round(5).tolist()
        elif save:
            valid = self.camera.dist>0.
            points = (origin+dirs[valid]*self.camera.dist[valid,None]).round(5).tolist()
        return packet,points


def sample(p,world,cmd,delta,edges,scan):
    wheels = p.d.geom_xpos[p.w]
    z = (wheels[:,2]-R-world.ground(wheels[:,0])).reshape(2,2).min(axis=1)
    return dict(q=p.d.qpos.tolist(),v=p.d.qvel[0],target=cmd,front=z[0],rear=z[1],
                delta=delta.tolist(),edges=edges,scan=scan)
