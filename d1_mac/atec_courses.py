"""MuJoCo reconstructions of the ATEC terrain definitions, in metres.

Only geometry reaches MuJoCo. Profiles are for display and scoring, never
observations. A tile number is zero-based. See ATEC_COURSES.md for scope.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from d1_gpu_lab import assets
from .d435 import install, xyz
from .mixed_scene import Course

ROUTES = ('flat','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv',
          'pyramid_stairs','pyramid_stairs_inv')
EXTRA = ('flat_with_bin','pit_and_platform','pit_platform_lane','plane')
SEQUENCE = tuple(ROUTES[i] for i in (0,0,1,1,1,1,2,3,2,3,4,5,4,5,0))


def difficulties():
    """Generator seed 0. The choice is overridden, the RNG draw still happens."""
    rng = np.random.default_rng(0)
    for _ in SEQUENCE:
        rng.choice(6,p=[.1,.1,.2,.2,.2,.2])
        yield float(rng.uniform())


DIFFICULTY = tuple(difficulties())


def tile_index(route,seed):
    if 0 <= seed < len(SEQUENCE) and SEQUENCE[seed]==route:
        return seed
    candidates = [i for i,r in enumerate(SEQUENCE) if r==route]
    return candidates[seed%len(candidates)]


def _box(world,x0,x1,z,y=0.,width=20.,*,bottom=None,yaw=0.):
    bottom = z-.2 if bottom is None else bottom
    ET.SubElement(world,'geom',type='box',group='0',
                  pos=xyz([.5*(x0+x1),y,.5*(z+bottom)]),
                  size=xyz([.5*(x1-x0),.5*width,.5*(z-bottom)]),
                  euler=xyz([0.,0.,yaw]))


def _grid(route,seed,degree,level,short):
    """Height data in [world Y, world X] order, 10 cm pitch in both axes."""
    if short:
        n = 51
    else:
        n = 201
    h = np.zeros((n,n))
    if route=='random_rough':
        h[3:-3,3:-3] = np.random.default_rng(seed).integers(1,6,(n-6,n-6))*.02*level
    else:
        slope = (.39+.01*degree)*level
        if short:
            a = np.minimum(np.arange(n),np.arange(n)[::-1])
            h = slope*.1*np.minimum(12,np.minimum.outer(a,a))
        else:
            # The original 0.25 m border rounds up to 3 pixels at 10 cm.
            t = 1.-abs(np.arange(195)-97)/97.
            field = int(slope*9.75/.005)*np.outer(t,t)
            h[3:-3,3:-3] = np.rint(np.minimum(field,field[85,85]))*.005
        if route.endswith('_inv'):
            h *= -1.
    return h


def _heightfield(root,world,x0,h):
    span = .1*(len(h)-1)
    lo = float(h.min())
    extent = max(float(h.max())-lo,.0001)
    ET.SubElement(root.find('asset'),'hfield',name='atec_field',
                  nrow=str(len(h)),ncol=str(len(h)),
                  size=xyz([span/2,span/2,extent,.2]))
    ET.SubElement(world,'geom',type='hfield',hfield='atec_field',
                  name='tile',group='0',pos=xyz([x0+span/2,0.,lo]))
    _box(world,-3.,x0,0.)
    _box(world,x0+span,x0+span+6.,0.)
    return (h-lo)/extent


def _stairs(world,x0,rise,short):
    # Isaac Lab generates 26 rings and one central platform for this config.
    rings = 3 if short else int((20.-2.-3.)//.60)+1
    size = 4.3 if short else 18.
    margin = 0. if short else 1.
    lo,hi = x0+margin,x0+margin+size
    middle = (lo+hi)/2
    base = min(0.,(rings+1)*rise)-.2
    _box(world,-3.,lo,0.,bottom=base)
    _box(world,hi,hi+6.,0.,bottom=base)
    if margin:
        for sign in (-1.,1.):
            _box(world,lo,hi,0.,sign*9.5,1.,bottom=base)
    profile = [(-3.,0.)]
    for i in range(rings):
        a,b = lo+i*.3,hi-i*.3
        z = (i+1)*rise
        _box(world,a,a+.3,z,width=b-a,bottom=base)
        _box(world,b-.3,b,z,width=b-a,bottom=base)
        for sign in (-1.,1.):
            _box(world,a+.3,b-.3,z,sign*(middle-a-.15),.3,bottom=base)
        profile.extend([(a,i*rise),(a,z)])
    a = lo+rings*.3
    _box(world,a,hi-rings*.3,(rings+1)*rise,width=size-.6*rings,bottom=base)
    profile.extend([(a,rings*rise),(a,(rings+1)*rise)])
    return profile+[(2*middle-x,z) for x,z in reversed(profile)]


def _auxiliary(world,route):
    if route=='flat_with_bin':
        # Translate the original floor top (+45 mm) to zero for the D1 reset.
        _box(world,-10.,10.,0.)
        ET.SubElement(world,'geom',type='cylinder',pos='7 0 -.02',size='1 .025',group='0')
        segments = 64
        for phi in 2*np.pi*np.arange(segments)/segments:
            x = 7.+.99*np.cos(phi)
            _box(world,x-.01,x+.01,.505,.99*np.sin(phi),
                 2*np.tan(np.pi/segments),bottom=.005,yaw=phi)
        return [(-10.,0.),(6.,0.),(6.,.505),(6.02,.505),(6.02,.005),
                (7.98,.005),(7.98,.505),(8.,.505),(8.,0.),(10.,0.)]
    # TaskDEnvCfg overrides both ranges from terrain.py. Translate laterally
    # to put D1 in the chosen lane, leaving both alternatives present.
    y = -2. if route=='pit_platform_lane' else 2.
    width = 1.3+.1*DIFFICULTY[0]
    height = 1.+.2*DIFFICULTY[0]
    z = height if y<0 else -1.
    lo,hi = 3.-width/2,3.+width/2
    _box(world,-3.,lo,0.,y,7.,bottom=-1.)
    _box(world,hi,9.,0.,y,7.,bottom=-1.)
    _box(world,lo,hi,-1.,y,7.)
    for sign in (-1.,1.):
        _box(world,lo,hi,0.,y+sign*3.45,.1,bottom=-1.)
    _box(world,lo,hi,height,y+2.,3.,bottom=0.)
    return [(-3.,0.),(lo,0.),(lo,z),(hi,z),(hi,0.),(9.,0.)]


def build(route,seed=0,level=1.,short=False):
    """Return a D435 Course. Use RouteFinish for these two-way surfaces.

    Level scales vertical relief only. For the 15 full A tiles use
    build(SEQUENCE[i],seed=i). Different seeds resample rough patches.
    """
    if route not in ROUTES+EXTRA or not 0.<level<=2. or seed<0:
        raise ValueError('Expected an ATEC route, nonnegative seed and level in (0,2]')
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.remove(world.find("geom[@name='floor']"))
    ET.SubElement(ET.SubElement(root,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
    install(root)
    x0 = 1.5
    field = None
    if route in ('flat','plane'):
        _box(world,-3.,28.,0.)
        profile = [(-3.,0.),(28.,0.)]
    elif route in EXTRA:
        profile = _auxiliary(world,route)
    else:
        degree = DIFFICULTY[tile_index(route,seed)]
        if route.startswith('pyramid_stairs'):
            rise = (.05+.15*degree)*level*(-1. if route.endswith('_inv') else 1.)
            profile = _stairs(world,x0,rise,short)
        else:
            h = _grid(route,seed,degree,level,short)
            field = _heightfield(root,world,x0,h)
            profile = [(-3.,0.)]+[(x0+.1*i,float(z)) for i,z in enumerate(h[len(h)//2])]
            profile.append((28.,0.))
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    if field is not None:
        model.hfield_data[:] = field.ravel()
    result = Course(model,profile,[],True)
    result.ground_relative = True
    return result
