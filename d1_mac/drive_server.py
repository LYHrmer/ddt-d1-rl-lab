"""Interactive D1 driving in MuJoCo. No physical robot or external commands.

Run python -m d1_mac.drive_server [--host 127.0.0.1] [--port 7860].
GET / serves the self-contained viewer. POST /api/drive exchanges an input
heartbeat and one snapshot. A server clock steps physics independently of
the browser refresh rate and brakes when commands become stale.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import re
from threading import Event, Lock, Thread
from time import monotonic

import mujoco as mj
import numpy as np

from . import atec_courses
from .continuous_stress import panels
from .elevation import DX, DY, X, SHAPE, RAYS, T_BODY_CAMERA, project
from .mixed_scene import Sensors, course
from .sidestep import SideStep
from .vector_policy import VectorPolicy
from .fusion_policy import Fusion
from .balance_world import COURSES as LONG_COURSES
from . import nav_carts, nav_people, nav_world, vector_obstacle, quad_world
from .step_env import DT, START, SPRINT_RATE, Plant
from .timing import TimingDriver
from .visual_model import make_visual_model

WEIGHTS = Path(__file__).parent/'results/eight/fit/refined.npz'
MIXED = {'fusion':(0,.05),'fusion_70':(28831,.07),'fusion_80':(28704,.08)}
REPLAYS = {'quad_44112':('quad_cross',44112), 'quad_43202':('quad_cross',43202),
           'quad_43202_slow':('quad_split',43202), 'quad_44111':('quad_split',44111),
           'quad_48131':('quad_split',48131), 'quad_48108':('quad_cross',48108),
           'quad_50123':('quad_cross',50123), 'quad_48131_slow':('quad_split',48131),
           'quad_52101':('quad_cross',52101), 'quad_52124':('quad_split',52124),
           'quad_52101_058':('quad_cross',52101), 'quad_52101_062':('quad_cross',52101),
           'quad_54122_split':('quad_split',54122), 'quad_54123_split':('quad_split',54123),
           'quad_54123_cross':('quad_cross',54123),
           'quad_52101_6075':('quad_cross',52101), 'quad_52101_6175':('quad_cross',52101),
           'quad_52101_6325':('quad_cross',52101), 'quad_56123_split':('quad_split',56123)}
COURSES = {'fusion':'高速混合越障','fusion_70':'混合 7 cm · #28831','fusion_80':'混合 8 cm · #28704',
          **LONG_COURSES, **quad_world.COURSES,
           'quad_44112':'复合越野道 · #44112', 'quad_43202':'复合越野道 · #43202',
           'quad_43202_slow':'左右错台 · #43202', 'quad_44111':'左右错台 · #44111',
           'quad_48131':'变速错台 · #48131', 'quad_48108':'复合越野道 · #48108',
           'quad_50123':'变速复合道 · #50123', 'quad_48131_slow':'低速起步错台 · #48131',
           'quad_56123_split':'变速错台 · #56123',
           'quad_52101_6075':'复合道 · #52101 · 0.6075 m/s',
           'quad_52101_6175':'复合道 · #52101 · 0.6175 m/s',
           'quad_52101_6325':'复合道 · #52101 · 0.6325 m/s',
           'quad_52101_058':'复合道 · #52101 · 0.58 m/s',
           'quad_52101_062':'复合道 · #52101 · 0.62 m/s',
           'quad_54122_split':'变速错台 · #54122', 'quad_54123_split':'变速错台 · #54123',
           'quad_54123_cross':'变速复合道 · #54123',
           'quad_52101':'复合道 · #52101 · 0.60 m/s', 'quad_52124':'变速错台 · #52124',
           'stairs_50':'四级 5 cm', 'stairs_60':'四级 6 cm', 'stairs_70':'四级 7 cm',
           'stairs_80':'四级 8 cm', 'mixed_60':'碎路、坡道与 6 cm 楼梯',
           'uneven':'不等高楼梯', 'flat':'平地', 'slalom':'相机绕桩', 'rollers':'连续起伏',
           'bumps':'减速带', 'dip':'缓坡凹坑', 'slope':'ATEC 正坡', 'slope_inv':'ATEC 反坡',
           **nav_world.COURSES}
PACE_SPLIT = (150,300,450,600,800,1050,1350)
PACE_SHIFT = (131,295,452,596,810,1035,1327)
PACED = {'quad_48131':(.68,.52,PACE_SPLIT), 'quad_48131_slow':(.52,.68,PACE_SPLIT),
         'quad_50123':(.67,.54,(138,313,442,608,790,1015,1305)),
         'quad_52124':(.66,.53,(122,289,459,586,823,1026,1343)),
         'quad_54122_split':(.65,.54,PACE_SHIFT), 'quad_54123_split':(.65,.54,PACE_SHIFT),
         'quad_54123_cross':(.54,.65,PACE_SHIFT),
         'quad_56123_split':(.64,.55,(128,287,456,585,802,1038,1342))}
OFFROAD = quad_world.COURSES.keys() | REPLAYS.keys()
FUSED = MIXED.keys() | LONG_COURSES.keys()
TIMEOUT = .45
EXPIRE = 120.
SESSION = re.compile(r'[a-zA-Z0-9_-]{16,64}')
LOG = logging.getLogger('d1.drive')


def config():
    return dict(courses=[dict(id=k,name=v) for k,v in COURSES.items()],dt=DT,
                speed=[-.45,.8],flat_max=5.0,vy=.25,yaw_rate=.70,timeout=TIMEOUT)


def validate(packet):
    if not isinstance(packet,dict):
        raise ValueError('需要驾驶指令')
    token = packet.get('session')
    name = packet.get('course','stairs_50')
    if not isinstance(token,str) or not SESSION.fullmatch(token):
        raise ValueError('无效的驾驶会话')
    if not isinstance(name,str) or name not in COURSES:
        raise ValueError('未知地形')
    nav_world.check_challenge(name,packet.get('challenge','off'))
    if packet.get('skill') not in (None,'align','scan','roll','step','jump','detour','manual'):
        raise ValueError('无效的试验道动作')
    nav_carts.check_seed(packet.get('motionSeed',42))
    cap = 5. if name=='flat' else 2.2 if name in FUSED else .8
    for key,low,high in [('speed',-.45,cap),('turn',-1.,1.),('side',-1.,1.),
                         ('vy',-.25,.25),('yaw_rate',-.7,.7)]:
        value = packet.get(key,0.)
        if type(value) not in (float,int) or not low<=value<=high:
            raise ValueError('速度、横移或转向指令超出允许范围')
    for key in ('reset','stop','paused','peopleReact','jump'):
        if type(packet.get(key,False)) is not bool:
            raise ValueError('无效的控制开关')
    return token,name


def world_for(name,layout=0,*,challenge='off'):
    """Cache only canonical layouts so route aliases cannot hold stale worlds."""
    nav_world.check_challenge(name,challenge)
    return _cached_world(*REPLAYS.get(name,(name,layout)),challenge)


@lru_cache(maxsize=len(COURSES)+4)
def _cached_world(name,layout,challenge):
    """Share read-only geometry, never mutable simulation or perception state."""
    if name in quad_world.COURSES:
        return quad_world.course(name,layout)
    if name in LONG_COURSES:
        from .balance_world import course as long_course
        return long_course(name,layout)
    if name in MIXED:
        from .fusion_world import course as mixed_track
        seed,rise = MIXED[name]
        return mixed_track(layout or seed,rise=rise)
    if name in nav_world.COURSES:
        return nav_world.course(name,challenge,pillar_side=-1 if layout==-1 else 1)
    if name=='slalom':
        return vector_obstacle.course(layout)
    if name=='flat':
        return course('flat',d435=True)
    if name in ('slope','slope_inv'):
        return atec_courses.build('hf_pyramid_'+name,short=True)
    if name in ('rollers','bumps','dip'):
        kind = 'speed_bumps' if name=='bumps' else name
        return course('plain',approach=panels(kind,42),d435=True)
    if name not in COURSES:
        raise ValueError('未知地形')
    if name=='uneven':
        geometry = ((.05,.06,.07,.06),(.285,.315,.295))
    else:
        geometry = ((int(name[-2:])*.001,)*4,(.30,)*3)
    return course('mixed' if name=='mixed_60' else 'stairs',d435=True,
                  stair_geometry=geometry)


@lru_cache(maxsize=1)
def visual():
    model = make_visual_model(d435=True)
    ids = np.flatnonzero((model.geom_group==2)&(model.geom_type==mj.mjtGeom.mjGEOM_MESH))
    return model,ids


def poses(qpos):
    model,ids = visual()
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_fwdPosition(model,data)
    quats = np.empty((len(ids),4))
    for j,geom in enumerate(ids):
        mj.mju_mat2Quat(quats[j],data.geom_xmat[geom])
    return np.column_stack([data.geom_xpos[ids],quats[:,[1,2,3,0]]]).round(7).tolist()


def grid(local):
    z,confidence,age = local.grid()
    valid = (confidence>0)&np.isfinite(age)&np.isfinite(z)
    result = np.full(z.shape,None,dtype=object)
    if valid.any():
        seen = np.flatnonzero(valid.any(1))
        row = seen[np.argmin(abs(X[seen]))]
        zero = np.median(z[row,valid[row]])
        result[valid] = np.rint((z[valid]-zero)*100.).astype(int)
    return result.ravel().tolist()


def instant_grid(depth,gravity):
    """Single exposure only, without carrying straight tracks around corners."""
    x,y,h,valid = project(depth,gravity)
    result = np.full(SHAPE,None,dtype=object)
    valid &= (abs(y)<.50)
    if valid.any():
        i = ((x[valid]+.6)/DX).astype(int)
        j = ((y[valid]+.5)/DY).astype(int)
        heights = h[valid]
        z = np.full(SHAPE,-np.inf)
        np.maximum.at(z,(i,j),heights)
        seen = np.isfinite(z)
        result[seen] = np.rint((z[seen]-np.percentile(heights,10))*100.).astype(int)
    return result.ravel().tolist()


def navigation_ranges(depth,rot):
    """D435 optical Z to 13 level azimuth sectors, in metres from the camera."""
    # Exactly the same 40 x 120 pixels as WASM. Do not use the HUD's grid,
    # which drops vertical returns and everything outside the wheel tracks.
    z = depth[:,::2]
    valid = (z>=.18)&(z<=5.)
    if not valid.any():
        return None
    rays = np.einsum('ij,kj->ik',RAYS[:,::2][valid],rot)
    dx,dy,dz = (rays*z[valid,None]).T
    yaw = math.atan2(rot[1,0],rot[0,0])
    c,s = math.cos(yaw),math.sin(yaw)
    angles = np.degrees(np.arctan2(c*dy-s*dx,c*dx+s*dy))
    bins = np.floor(angles/5.+6.5).astype(int)
    # Reject the floor and low treatments using gravity and nominal ride
    # height. No positions, obstacle identities or terrain labels are used.
    keep = (bins>=0)&(bins<13)&(dz + rot[2]@T_BODY_CAMERA > -.23)
    distances = np.full(13,4.)
    np.minimum.at(distances,bins[keep],np.hypot(dx[keep],dy[keep]))
    return np.maximum(.18,distances).round(3).tolist()


# Virtual, levelled rear scanner. Group 0 includes the environment, carts and
# pedestrians. D1 and its camera rig occupy other groups and cannot self-hit.
REAR_GROUPS = np.array([1,0,0,0,0,0],dtype=np.uint8)
REAR_AZIMUTHS = np.deg2rad(np.arange(100,261,5))


def rear_ranges(p,yaw):
    """33 rear beams in metres, left to right, maximum range 3 m."""
    x,y,z = p.d.qpos[:3]
    origin = np.array([x-.40*math.cos(yaw),y-.40*math.sin(yaw),z-.125])
    hit = np.empty(1,dtype=np.int32)
    direction = np.zeros(3)
    depth = []
    for angle in REAR_AZIMUTHS+yaw:
        direction[0],direction[1] = math.cos(angle),math.sin(angle)
        d = mj.mj_ray(p.m,p.d,origin,direction,REAR_GROUPS,True,-1,hit)
        depth.append(math.floor(d*1000+.5)/1000 if 0.<=d<3. else 3.)
    return depth


class LandingStats:
    """Read-only 2 ms monitor for learned jumps on a global route."""
    def __init__(self):
        self.rail = None
        self.totals = dict(count=0,pitchDeg=0.,rollDeg=0.,tiltDeg=0.,settleS=0.,impactG=0.)
        self.armed = self.flight = self.samples = self.last_bad = 0

    def watch_rail(self,m,rail):
        self.rail = rail
        self.parts = [i for i in range(m.ngeom) if m.geom_bodyid[i] and (
            m.geom_contype[i]&m.geom_conaffinity[rail] or m.geom_contype[rail]&m.geom_conaffinity[i])]

    def arm(self):
        # Reject short rebounds during compression and ignore unrelated
        # contacts if no sustained flight occurs within the motor sequence.
        self.armed,self.flight = 500,0

    def record(self,p):
        d = p.d
        if self.rail is not None and (self.armed or self.samples):
            gap = min(mj.mj_geomDistance(p.m,d,i,self.rail,.6,None) for i in self.parts)
            self.totals['bodyGapM'] = min(self.totals.get('bodyGapM',.6),gap)
        if self.armed:
            self.armed -= 1
            if not d.ncon:
                self.flight += 1
                return
            if self.flight<50:
                self.flight = 0
                return
            self.armed = 0
            self.samples,self.last_bad = 200,0
            self.totals['count'] += 1
        if not self.samples:
            return
        r = d.xmat[p.b]
        pitch = abs(math.degrees(math.atan2(-r[6],math.hypot(r[0],r[3]))))
        roll = abs(math.degrees(math.atan2(r[7],r[8])))
        agg = self.totals
        # World-up acceleration of the floating base, sampled at the physics rate.
        agg['impactG'] = max(agg['impactG'],float(d.qacc[2])/9.81)
        agg['pitchDeg'] = max(agg['pitchDeg'],pitch)
        agg['rollDeg'] = max(agg['rollDeg'],roll)
        agg['tiltDeg'] = max(agg['tiltDeg'],math.hypot(pitch,roll))
        self.samples -= 1
        if (not d.ncon or max(pitch,roll)>1. or abs(d.qvel[2])>.15 or
                max(abs(d.qvel[3]),abs(d.qvel[4]))>.20):
            self.last_bad = 200-self.samples
        # Require the final 100 ms of the 400 ms window to remain stable.
        if not self.samples and self.last_bad>150:
            self.last_bad = 200
        agg['settleS'] = max(agg['settleS'],self.last_bad*.002)


class SteeringSensors(Sensors):
    """Project the same integrated IMU velocity onto the current heading."""
    def __init__(self):
        super().__init__(None,True,elevation=True)
        self.velocity = np.zeros(2)
        from .sense_bus import Bus
        self.bus = Bus()
        self.travel = np.zeros(2)
        self.barriers = set()
        self.wheel_surface = None
        self.wheel_contact = False
        self.collision = False
        self.tracks = ()
        self.people = False
        self.motion_ticks = 0
        self.motion_active = False
        self.work_j = self.landing = self.energy = None

    def record(self,p,action):
        if self.work_j is not None:
            self.work_j += .002*float(np.maximum(0,p.d.actuator_force*p.d.actuator_velocity).sum())
        if self.landing is not None:
            self.landing.record(p)
        if self.energy is not None:
            self.energy.record(p)
        if self.motion_active:
            self.motion_ticks += 1
            if self.people:
                nav_people.position(p.d,self.tracks,self.motion_ticks)
            else:
                nav_carts.position(p.d,self.tracks,self.motion_ticks*.002)
        rot = p.d.xmat[p.b].reshape(3,3)
        self.velocity += (rot[:2]@p.d.sensordata[:3])*.002
        self.travel += self.velocity*.002
        self.bus.record(p)
        if self.barriers and not self.collision:
            self.check_contacts(p)

    def check_contacts(self,p):
        if self.wheel_surface is None:
            self.collision |= any(g in self.barriers for g in p.d.contact.geom.reshape(-1))
            return
        # Only a wheel on the target rail is a permitted rolling contact.
        # Body, second obstacle and all jump contacts remain terminal.
        for a,b in p.d.contact.geom:
            if b==self.wheel_surface:
                a,b = b,a
            if a==self.wheel_surface and b in p.w:
                self.wheel_contact = True
            elif a in self.barriers or b in self.barriers:
                self.collision = True

    def lateral_speed(self,rot):
        axis = rot[:2,1]
        return float(self.velocity@axis)/max(.25,math.hypot(*axis))

    def forward_speed(self,rot):
        axis = rot[:2,0]
        return float(self.velocity@axis)/max(.25,math.hypot(*axis))


@lru_cache(maxsize=2)
def template(weights):
    return TimingDriver(42,weights,d435=True)


def manual_climb(cmd,speed,delta,edges):
    """Small, camera-gated front swing and wheel assist for sustained key presses."""
    load = max((min(1.,(h-.055)/.010,(.58-d)/.12,(d+.32)/.10)
                for d,h in edges if .055<h<=.125),default=0.)
    if load<=0.:
        return delta
    # The trained tall-step transfer already increases knee flexion and drive.
    # Fade out most of the additional keyboard assist as the measured rise grows.
    high = max((min(1.,(h-.072)/.006) for d,h in edges if .072<h<=.125),default=0.)
    scale = load*(1.-.70*np.clip((cmd-.60)/.20,0.,1.))*(1.-.78*high)
    correction = 1.5*scale*np.clip((.84+.4*(cmd-.60)-speed)*4.,0.,1.)
    out = delta.copy()
    out[2::3] = np.clip(delta[2::3]+correction,-5.,5.)
    out[1] = np.clip(delta[1]*(1.+.20*scale),-.40,.40)
    return out


def jump_legs(frame):
    """Body-relative joint offsets for one 50 Hz jump cycle, in radians.

    Tuned in MuJoCo for a straight 1.20 m/s approach to a 5 x 4 cm bar.
    Match jumpLegs in drive_wasm.js. All commands still pass through the
    normal actuator queue, position limits and torque saturation.
    """
    if frame<14:  # Compress gradually, preserving wheel support.
        scale = (.11,.30,.55,.80,1.)[min(frame//2,4)]
        front = rear = (0.,.231*scale,-.393*scale)
    elif frame<19:  # Push off with a fore/aft pitch bias.
        front,rear = (0.,.25,.35),(0.,.08,.40)
    elif frame<29:  # Tuck all four wheels.
        front,rear = (0.,.13,-.40),(0.,.162,-.40)
    elif frame<35:  # Extend the front axle first.
        front,rear = (0.,.094,.082),(0.,-.10,-.261)
    elif frame<41:  # Absorb touchdown.
        front,rear = (0.,-.002,-.105),(0.,-.02,-.105)
    else:
        front = rear = (0.,0.,0.)
    return (front,front,rear,rear)


class Session:
    """A private world and controller. Control ticks are always 20 ms."""
    def __init__(self,name,weights=WEIGHTS,*,legacy=False,layout=0,policy=None,
                 previous=False,blind=False,fusion_weights=None,world=None,baseline=False,recovery_weights=None,
                 balance=True,balance_weights=None,quad=True,quad_weights=None,
                 traction=True,traction_weights=None,feedback=True,relay=True,relay_weights=None,
                 stride=True,stride_weights=None,tempo=True,tempo_weights=None,
                 support=True,support_weights=None,use_range=True,range_weights=None,challenge='off',motion_seed=42,
                 people_react=True,stair_policy='phase'):
        self.name,self.weights = name,weights
        self.legacy = legacy
        self.challenge = challenge
        self.jump_request = False
        self.jumpFrame = None
        self.jump_phase = ''
        self.crossing = self.skill_request = None
        self.motion_seed = motion_seed
        people = challenge in nav_people.MODES
        if people:
            self.motion_kind = challenge
            side,tracks = nav_people.generate(challenge,motion_seed,people_react)
            # Cache at most two mirrored pillar layouts, independent of seed.
            layout = side if challenge in nav_people.PILLAR else 0
        else:
            self.motion_kind,tracks = nav_carts.generate(challenge,motion_seed)
        self.world = world if world is not None else world_for(name,layout,challenge=self.motion_kind or challenge)
        self.fused = name in FUSED and not previous
        self.recovery = None
        self.balance = False
        if self.fused and not baseline and fusion_weights is None:
            from .recovery_policy import Recovery
            self.balance = balance and recovery_weights is None
            if self.balance:
                from .balance_policy import Balance
                self.recovery = Balance(balance_weights)
            else:
                self.recovery = Recovery(recovery_weights)
        self.quad = None
        self.traction = bool(name in OFFROAD and quad and traction and quad_weights is None)
        self.relay = bool(self.traction and relay and traction_weights is None)
        self.stride = bool(self.relay and stride and relay_weights is None)
        self.tempo = bool(self.stride and tempo and stride_weights is None)
        self.support = bool(self.tempo and support and tempo_weights is None)
        self.use_range = bool(self.support and use_range and support_weights is None)
        if self.use_range:
            from .range_policy import Range
            self.quad = Range(range_weights,feedback=feedback)
        elif self.support:
            from .support_policy import Support
            self.quad = Support(support_weights,feedback=feedback)
        elif self.tempo:
            from .tempo_policy import Tempo
            self.quad = Tempo(tempo_weights,feedback=feedback)
        elif self.stride:
            from .stride_policy import Stride
            self.quad = Stride(stride_weights,feedback=feedback)
        elif self.relay:
            from .relay_policy import Relay
            self.quad = Relay(relay_weights,feedback=feedback)
        elif self.traction:
            from .traction_policy import Traction
            self.quad = Traction(traction_weights,feedback=feedback)
        elif name in OFFROAD and quad:
            from .quad_policy import Quad
            self.quad = Quad(quad_weights)
        self.blind = blind
        self.p = Plant(self.world.model,fast_flat=(name=='flat' and not legacy) or self.fused)
        self.actor = VectorPolicy(policy) if not legacy else None
        self.obstacle = (Fusion(fusion_weights) if self.fused else
                         vector_obstacle.Obstacle() if name in ('slalom','fusion') else None)
        self.request = (0.,0.,0.)
        self.vy = self.yaw_rate = 0.
        self.vector_mode = False
        self.frame = [None]*2560
        self.nav_depth = self.nav_depth_time = self.nav_depth_pose = None
        self.rear_depth = self.rear_depth_time = self.rear_depth_pose = None
        if getattr(self.world,'ground_relative',False):
            self.p.reference_ground = np.asarray(self.world.profile).T
        self.width = getattr(self.world,'width',2.6 if name.startswith('slope') else 3.3)
        self.goal = getattr(self.world,'goal',16.35 if name in FUSED else None)
        self.xmax = self.goal+1. if self.goal is not None else 69.2 if name=='flat' else 19.2
        self.driver = deepcopy(template(weights))
        # Navigation uses the vector controller and its own jump program.
        # Do not initialize the stair estimator with an unrelated history.
        self.grip = None
        self.sense = None
        self.arc = stair_policy=='arc' and not legacy
        self.orbit = (stair_policy=='orbit' or self.arc) and not legacy
        self.sensor_policy = (stair_policy=='sense' or self.orbit) and not legacy
        self.orbit_scan = False
        if not legacy and name not in nav_world.COURSES:
            if self.sensor_policy:
                from .grip_sense import Sense
                self.grip = Sense()
            elif stair_policy=='delta':
                from .grip_delta import Delta
                self.grip = Delta()
            elif stair_policy=='chain':
                from .grip_chain import Chain
                self.grip = Chain()
            elif stair_policy=='blend':
                from .grip_blend import Blend
                self.grip = Blend()
            elif stair_policy in ('horizon','horizon-active'):
                from .grip_horizon import Horizon, active_choice
                self.grip = Horizon(params=active_choice()[1] if stair_policy=='horizon-active' else None)
            elif stair_policy in ('conditional','conditional-raw'):
                from .grip_conditional import Conditional, DEFAULT
                self.grip = Conditional(params=DEFAULT if stair_policy=='conditional-raw' else None)
            elif stair_policy in ('split-value','balanced-value'):
                from .grip_split_value import SplitValue,BalancedValue
                self.grip = (BalancedValue if stair_policy=='balanced-value' else SplitValue)()
            elif stair_policy=='effect':
                from .grip_effect import Effect
                self.grip = Effect()
            elif stair_policy=='settle':
                from .grip_settle import Settle
                self.grip = Settle()
            elif stair_policy=='feedback':
                from .grip_feedback import Feedback
                self.grip = Feedback()
            elif stair_policy=='phase':
                from .grip_phase import Phase
                self.grip = Phase()
            elif stair_policy in ('margin','margin-wheel'):
                from .grip_margin import Margin
                self.grip = Margin(omit='legs' if stair_policy=='margin-wheel' else None)
            elif stair_policy=='axle':
                from .grip_axle import Axle
                self.grip = Axle()
            else:
                raise ValueError('Unknown native stair policy')
        self.sensors = SteeringSensors()
        self.navigation = name in nav_world.COURSES
        if self.obstacle or self.navigation:
            self.sensors.barriers = {self.world.model.geom('barrier_'+str(i)).id
                                     for i in range(len(self.world.boxes))}
        if tracks:
            self.sensors.tracks = tracks
            self.sensors.people = people
            kind = 'person' if people else 'cart'
            self.sensors.barriers.update(self.world.model.geom(f'barrier_{kind}_{i}').id for i in range(len(tracks)))
            if people:
                nav_people.position(self.p.d,tracks,0)
            else:
                nav_carts.position(self.p.d,tracks,0.)
            mj.mj_forward(self.p.m,self.p.d)
        self.target = self.turn = self.fold = self.steer = self.rotation = 0.
        self.gait,self.side = SideStep(),0.
        self.paused = self.started = self.manual = False
        self.terminal = None
        self.peak_pitch = 0.
        self.last_input = 0.
        for _ in range(START):
            self.step(0.)
        if self.navigation and challenge.startswith(('link','leap')):
            from .p0_meter import LiveMeter
            self.sensors.work_j = 0.
            self.sensors.landing = LandingStats()
            self.sensors.energy = LiveMeter(self.p)
        if self.navigation and not self.blind:
            # Offer the first frame before the first motion command.
            self._capture_nav_depth(self.sensors.depth(self.p)[0])
            self._capture_rear_depth()
            if challenge.startswith(('leap','link')):
                from .jump_control import Crossing
                self.crossing = Crossing(global_route=challenge.startswith('link'),
                                         power=challenge!='leapPrevious',recovery=challenge!='leapPower',
                                         impact=challenge!='leapRecovery')
                if self.sensor_policy:
                    self.crossing.odom = self.sensors.travel
                if challenge.startswith('leap'):
                    self.crossing.capture(self.p)
                self.rails = [(b, self.p.m.geom(f'barrier_{i}').id)
                              for i,b in enumerate(self.world.boxes) if b['kind']=='hurdle']
                self.rail_geom = self.rails[0][1]
                if challenge.startswith('leap'):
                    self.sensors.landing.watch_rail(self.p.m,self.rail_geom)

    def _capture_rear_depth(self):
        p = self.p
        stamp = round((p.tick-START)*DT,3)
        if stamp==self.rear_depth_time:
            return
        rot = p.d.xmat[p.b]
        yaw = math.atan2(rot[3],rot[0])
        self.rear_depth = rear_ranges(p,yaw)
        self.rear_depth_time = stamp
        loc = self.sensors.travel if self.sensor_policy else p.d.qpos[:2]
        self.rear_depth_pose = [float(loc[0]),float(loc[1]),math.degrees(yaw)]

    def _capture_nav_depth(self,depth):
        # Freeze the locating pose at exposure, before the next physics step.
        p = self.p
        rot = p.d.xmat[p.b].reshape(3,3)
        self.nav_depth = navigation_ranges(depth,rot)
        self.nav_depth_time = round((p.tick-START)*DT,3)
        loc = self.sensors.travel if self.sensor_policy else p.d.qpos[:2]
        self.nav_depth_pose = [float(loc[0]),float(loc[1]),
                               math.degrees(math.atan2(rot[1,0],rot[0,0]))]

    def command(self,packet,now):
        self.last_input = now
        self.paused = packet.get('paused',False)
        brake = self.terminal or self.paused or packet.get('stop') or packet.get('reset')
        x = float(packet.get('speed',0.))
        y = float(packet.get('vy',.18*packet.get('side',0.)))
        r = float(packet.get('yaw_rate',.45*packet.get('turn',0.)))
        if (self.name!='flat' and not self.fused) or self.legacy or y or r:
            x = min(.8,x)
        if self.name=='flat' and not brake and not self.legacy and not y and not r:
            x = min(x,5.)
            if x>2.2:
                self.p.enable_sprint()
        self.request = (0.,0.,0.) if brake else (x,y,r)
        self.jump_request = packet.get('jump') is True and not brake
        self.skill_request = packet.get('skill') if not brake else None
        self.started |= any(self.request)
        # Hub replies immediately after each input. Keep the last executed
        # depth-guided command visible until the next 50 Hz planning tick.
        if not (self.obstacle and self.request[0]>0. and not any(self.request[1:])) and not (
                self.crossing and self.skill_request and self.started and not brake):
            self._set_command(self._pace(*self.request),*self.request[1:])

    def _pace(self,x,y,r):
        # The demo supplies the recorded driver's commands. The policy never sees
        # the route ID, sequence or simulation time. Manual controls override it.
        if self.name in PACED and not y and not r:
            start,other,ticks = PACED[self.name]
            if x==start and sum(self.p.tick-START>=k for k in ticks)%2:
                return other
        return x

    def _set_command(self,x,y,r):
        # Previous manual pace ignores rolling/steering while stepping.
        if self.legacy and y:
            x = r = 0.
        self.target,self.vy,self.yaw_rate = x,y,r
        self.side = max(-1.,min(1.,y/.18))
        self.turn = max(-1.,min(1.,r/.45))

    def _jump(self, x, y, r, speed, rot):
        """One shot in the surveyed test lane. Tick in physics time, never UI time."""
        phase = self.jump_phase
        if phase in ('done','aborted'):
            return (x,y,r) if not self.jump_request else (0.,0.,0.)
        # A brake, command timeout or manual takeover also cancels an
        # already started sequence. Never queue a fresh push after a stop.
        if not self.jump_request or x<=0 or y or r:
            if phase:
                self.jump_phase = 'aborted'
                self.jumpFrame = None
            return x,y,r
        rail = self.world.boxes[-1]
        dx = rail['x'] - self.p.d.qpos[0]
        if self.jumpFrame is None:
            clear = (rail['kind']=='hurdle' and rail['hx']<=.020 and rail['hz']<=.025
                     and (phase or (dx>=2.3 and abs(speed)<.06))
                     and abs(self.p.d.qpos[1]-rail['y'])<.035 and rot[0,0]>.997 and rot[2,2]>.997
                     and self.nav_depth and min(self.nav_depth)>1.9
                     and (self.p.tick-START)*DT-self.nav_depth_time<=.16
                     and (dx>.74 or (dx>=.70 and 1.16<=speed<=1.26)))
            if not clear:
                self.jump_phase = 'aborted'
                return 0.,0.,0.
            if dx>.74:
                self.jump_phase = 'runup'
                return 1.2,0.,0.
            self.jumpFrame = 0
        else:
            self.jumpFrame += 1
        f = self.jumpFrame
        if f>=50:
            self.jumpFrame = None
            self.jump_phase = 'done'
            return x,y,r
        self.jump_phase = 'crouch' if f<14 else 'push' if f<19 else 'tuck' if f<29 else 'land'
        return 1.2,0.,0.

    def step(self,now):
        if self.terminal or self.paused or (self.sensors.tracks and not self.started and self.p.tick>=START):
            return
        if now-self.last_input>TIMEOUT:
            self.request = (0.,0.,0.)
        p = self.p
        rot = p.d.xmat[p.b].reshape(3,3)
        speed = self.sensors.forward_speed(rot)
        depth = None if self.blind else self.sensors.depth(p)[0]
        if p.tick>=START and (self.sensor_policy or getattr(self.grip,'sensor_policy',False)):
            if self.sense is None:
                from .sense_policy import LocalPolicy
                if self.arc:
                    from .arc_policy import Arc
                    self.sense = Arc()
                elif self.orbit:
                    from .orbit_policy import Orbit
                    self.sense = Orbit()
                else:
                    self.sense = LocalPolicy()
            p.v,p.axle_v = self.sense.sample(self.sensors.bus.read(p),p.d.xquat[p.b],p.v)
        if self.navigation and p.tick>=START and depth is not None:
            self._capture_nav_depth(depth)
        if self.navigation and not self.blind and p.tick>=START and (p.tick-START)%5==0:
            self._capture_rear_depth()
        x,y,r = self.request
        if (self.orbit and self.orbit_scan and self.crossing and self.crossing.phase=='done'
                and not self.sense.bypass):
            self.crossing = None
        if self.sense and not self.crossing and depth is not None and 0.<x<=.8 and not y and not r:
            # A second, dense exposure resolves the top and the landing patch.
            # Open a scan only within the range of the trained approach.
            from .jump_vision import jump_vision
            # Use the IMU heading to deskew subsequent transverse faces
            # after a manoeuvre leaves some residual yaw.
            deskew = self.orbit and (self.sense.previous>=0 or (getattr(self.sense,'arc',False) and abs(rot[1,0])>.001))
            view = jump_vision(p,transverse=True) if deskew else jump_vision(p)
            # The optical fit covers transverse faces up to 20 cm high.
            # Tall walls must not interrupt an ongoing avoidance manoeuvre.
            visible = (view and not view['clipped'] and view['height']<=.20 and 2.12<=view['distance']<=2.80
                       and abs(view['lateral'])<=.25 and view['width']>=.55 and view['depth']<=.40)
            if (self.orbit and visible) or (not self.orbit and view and not view['clipped'] and view['landing']=='clear'
                    and 2.30<=view['distance']<=2.78 and abs(view['lateral'])<=.15
                    and view['width']>=.90 and .01<=view['height']<=.12 and view['depth']<=.085):
                from .jump_control import Crossing
                self.crossing = Crossing(deskew=deskew)
                self.crossing.odom = self.sensors.travel
                self.rail_geom = None
                self.orbit_scan = self.orbit
                if self.orbit:
                    # Only the contact scorer needs a geometry handle. Never
                    # pass it to the optical option policy or the actuator.
                    if self.sensors.barriers:
                        centre = self.sensors.travel[0]+view['distance']
                        self.rail_geom = min(self.sensors.barriers,
                            key=lambda g:abs(p.d.geom_xpos[g,0]-centre))
        if self.challenge=='jump' and p.tick>=START and not self.sense:
            x,y,r = self._jump(x,y,r,speed,rot)
        if self.crossing:
            c = self.crossing
            if self.skill_request=='scan' and c.phase!='scan' and len(getattr(self,'rails',()))>1:
                # Scope the wheel-only contact exception to the observed strip.
                x0,y0 = p.d.qpos[:2]
                self.rail_geom = min(self.rails,key=lambda t: math.hypot(
                    t[0]['x']-x0-2.5*rot[0,0],t[0]['y']-y0-2.5*rot[1,0]))[1]
            align = c.global_route and self.skill_request=='align'
            request = self.skill_request
            if self.sense and (not getattr(self.sense,"arc",False) or c.global_route):
                request = self.sense.command(c,request,x,y,r,speed,self.sensors.travel)
            if getattr(self.sense,'arc',False) and not c.global_route:
                self.sense.measure(p,c,self.sensors.velocity,rot)
                request = self.sense.control(c,x,y,r,speed,self.sensors.travel)
            if request=='recenter':
                # Before opening the scan only. The original veto still applies
                # at every crossing, including the first frame after recovery.
                assert not c.phase and not c.skill
                c.corrected = True
                self.actor.heading = 0.
                x,y,r = self.sense.trim(c.odom)
            else:
                x,y,r = c.update(p,None if align else request,x,y,r,speed,rot)
            if self.sense and c.phase=='aborted' and x>0. and not y and not r:
                x = 0.
            corrected = getattr(c,'corrected',False) and c.phase in ('scan','runup','roll','step')
            if align or corrected or (c.global_route and c.phase in ('scan','runup','roll','step')):
                heading = math.atan2(rot[1,0],rot[0,0])
                # Track the signed corridor normal during the straight
                # approach and damp the turn gait's residual yaw.
                gain = 6.
                self.actor.heading = heading-gain*math.remainder(heading,math.pi)-.16*p.d.qvel[5]
            self.sensors.wheel_surface = self.rail_geom if c.phase in ('roll','step') else None
            self.jumpFrame = c.frame if c.skill=='manual' else None
        x = self._pace(x,y,r)
        # A held turn or side step after a sprint starts only once both the
        # wheel-speed reference and the longitudinal estimate have slowed.
        # Keep the operator request live while the vector policy brakes.
        if (p.scale[3]==SPRINT_RATE and (y or r)
                and max(abs(speed),abs(self.actor.vx))>1.05):
            x = y = r = 0.
        autonomous = bool(self.obstacle and self.started)
        if self.sense:
            # Shared terrain, collision avoidance and crossing option head.
            proposal = self.obstacle or self.sense.preview
            plan = proposal.step(depth,rot,self.sensors.velocity,x)
            if self.navigation or not self.obstacle:
                # A waypoint already supplies a velocity proposal. Keep the
                # original speed request on straight, traversable relief.
                if self.navigation or not plan['detected'] and plan.get('stage')!='align':
                    plan = dict(plan,vx=x,vy=y,yaw_rate=r,detected=False,stage='')
            x,y,r = self.sense.arbitrate(self.crossing,plan,x,y,r,speed)
            if self.fused:
                autonomous = self.request[0]>0. and not any(self.request[1:]) and self.sense.mode!='stairs'
            elif not self.obstacle:
                autonomous = self.sense.mode=='avoid' and not self.navigation
        elif self.obstacle:
            plan = self.obstacle.step(depth,rot,self.sensors.velocity,x)
            if x>0. and not y and not r:
                x,y,r = plan['vx'],plan['vy'],plan['yaw_rate']
            if self.fused:
                autonomous = self.request[0]>0. and not any(self.request[1:]) and not plan['terrain']
        self._set_command(x,y,r)
        pending = self.actor and self.actor.active and (
            not x or self.actor.level or self.actor.turn or self.actor.vx>.8)
        # A map route can keep an arbitrary heading while rolling straight.
        # Do not switch back to the +X terrain controller between turns.
        navigation = self.navigation and p.tick>=START
        self.vector_mode = bool(self.actor and (y or r or x>.8 or pending or autonomous or navigation))
        if self.vector_mode:
            # No terrain route labels, positions or true linear velocities enter
            # the learned controller. Reset stale straight-line tracks on return.
            if depth is not None:
                self.frame = instant_grid(depth,-rot[2])
            self.manual = True
            self.fold = self.steer = 0.
            wheel,steer,legs = self.actor.step(x,y,r,speed,self.sensors.lateral_speed(rot),
                                                math.atan2(rot[1,0],rot[0,0]),p.d.qvel[5])
            delta = np.zeros(6)
        else:
            if self.actor and self.actor.active:
                self.actor = VectorPolicy(self.actor.w)
            wheel,steer,legs,delta = self._original(p,rot,speed,depth)
            if self.fused and x>0. and plan['terrain']:
                yaw,rate = math.atan2(rot[1,0],rot[0,0]),p.d.qvel[5]
                trim = self.obstacle.trim(yaw,rate)
                if self.recovery:
                    trim = self.recovery.trim(trim,yaw,rate,getattr(self.driver.lift,'visible',()))
                steer += trim
        # The straight-line estimator did not observe this manoeuvre. Do not
        # resume a previous recovery or report stale authority on return.
        if self.manual and hasattr(self.grip,'in_recovery') and self.grip.checked:
            self.grip.reset()
        if self.quad is not None:
            if x>0. and not y and not r and not self.vector_mode:
                from .traction_policy import observe
                self.quad.force,self.quad.hubs = ((self.sense.loads,self.sense.hubs)
                                                  if self.sense else observe(p))
                legs,delta,correction = self.quad.step(depth,rot,p.d.qvel[3:6],speed,x,delta,self.sensors.velocity)
                steer += correction
            else:
                self.quad.reset()
        self.sensors.motion_active = bool(self.sensors.tracks and self.started)
        # The velocity policy has kept running. Only substitute commands
        # during the finite, explicitly triggered jump maneuver.
        frame = getattr(self,'jumpFrame',None)
        if self.navigation and type(frame) is int and 0<=frame<50:
            wheel,steer = (13.79*1.20+.40)/20.,0.
            legs,delta = jump_legs(frame),np.zeros(6)
        if self.crossing:
            wheel,steer,legs,delta = self.crossing.override(wheel,steer,legs,delta)
            if self.crossing.skill=='jump' and self.crossing.frame is not None:
                if self.crossing.frame==0 and self.sensors.landing is not None:
                    self.sensors.landing.arm()
                from .jump_balance import balance_action
                roll = math.atan2(rot[2,1],rot[2,2])
                pitch = math.atan2(-rot[2,0],math.hypot(rot[0,0],rot[1,0]))
                wheel,legs = balance_action(self.crossing.frame,pitch,roll,p.d.qvel[3:6],
                                            wheel,legs,self.crossing.program.get('gains'))
                wheel,legs = self.crossing.absorb(pitch,p.d.qvel[4],wheel,legs)
        share=getattr(self.grip,'drive_share',-1.)
        drive=share if share>=0. and not self.manual and not self.vector_mode and self.target>0. else None
        if p.advance(wheel,delta,self.sensors,steer=steer,leg_offsets=legs,drive_share=drive):
            self.terminal = 'fallen'
        if self.name in OFFROAD and p.tick>=START:
            # Record the peak at 50 Hz even when the UI reads less frequently.
            r = p.d.xmat[p.b]
            angle = math.degrees(math.atan2(-r[6],math.hypot(r[0],r[3])))
            self.peak_pitch = max(self.peak_pitch,abs(angle))
        x,y = p.d.qpos[:2]
        # mj_forward refreshes contacts once more after the final 2 ms step.
        if self.sensors.barriers:
            self.sensors.check_contacts(p)
        if self.sensors.collision:
            self.terminal = 'collision'
        elif self.navigation:
            # The hall has perimeter walls and no finish line. Crossing the
            # bounds of the floor would also be a failure, never a success.
            if not (self.world.profile[0][0]<x<self.world.profile[-1][0] and abs(y)<self.width*.5):
                self.terminal = 'collision'
        elif not self.terminal and (not -2.4<x<self.xmax or abs(y)>self.width*.5-.32 or
                                    (self.name=='slalom' and x>=6.2) or
                                    (self.goal is not None and x>=self.goal)):
            self.terminal = 'finish'
        if self.terminal:
            self.request = (0.,0.,0.)
            self._set_command(*self.request)

    def _original(self,p,rot,speed,depth):
        legs = self.gait.step(self.side)
        # Straight-course tracks assume a fixed heading. Retract them after
        # a significant gyro turn or a reverse manoeuvre, then re-observe.
        self.rotation += p.d.qvel[5]*DT
        returning = self.manual and (self.driver.map.last_tick!=p.tick-1 or
                                     (self.target>0. and not self.turn and legs is None))
        if abs(self.rotation)>.125 or returning:
            self.driver = deepcopy(template(self.weights))
            if self.balance:
                self.recovery.reset_edges()
            elif self.recovery:
                self.recovery.events.clear()
            self.driver.map.last_tick = p.tick-1
            self.driver.map.last_v = speed
            self.rotation = 0.
        self.manual = self.target<0. or bool(self.turn) or legs is not None
        cmd = max(0.,self.target)
        body = p.base_obs(cmd)
        body[3] = 10.*math.atan2(-rot[2,0],math.hypot(rot[0,0],rot[1,0]))
        if self.started and (self.turn or abs(rot[1,0])>.04 or rot[0,0]<0.):
            body[1:3] = speed,cmd-speed
        base = p.base_action(cmd,0.)
        if self.fused:
            self.driver.lift.fusion_lead = self.obstacle.w[17:19]
            self.driver.lift.recovery = self.recovery
        wheel,delta,edges = self.driver.step(p.tick,body,speed,-rot[2],depth,base)
        if cmd>0. and not self.turn and hasattr(self.driver,'grade'):
            delta = manual_climb(cmd,speed,delta,edges)
            if self.recovery:
                delta = self.recovery.drive(self.driver.map,body,speed,delta)
        if self.grip is not None and not self.manual:
            if hasattr(self.grip,'sense') and cmd>0.:
                from .traction_policy import observe
                loads = self.sense.loads if self.sense else observe(p)[0]
                delta = self.grip.step(body,speed,edges,delta,p.axle_v,loads)
            elif hasattr(self.grip,'sense'):
                self.grip.reset()
            else:
                delta = self.grip.step(body,speed,edges,delta)
        if self.target<0.:
            # No rear depth camera. Reverse is bounded manual rolling only.
            wheel = self.target*.689-.019
        # Bring the axles closer to reduce tyre scrub when steering. This
        # changes actual joint targets, never qpos or the drawn pose.
        self.fold += float(np.clip(min(1.,abs(self.turn)*4.)-self.fold,-.10,.10))
        self.steer += float(np.clip(self.turn-self.steer,-.18,.18))
        if self.fold:
            delta = delta.copy()
            delta[::3] = np.clip(delta[::3]+np.array([.25,-.25])*self.fold,-.25,.25)
        if legs is not None:
            self.fold = self.steer = wheel = 0.
            delta = np.zeros(6)
        return wheel,5.*self.steer,legs,delta

    def snapshot(self):
        p = self.p
        rot = p.d.xmat[p.b].reshape(3,3)
        x,y,z = map(float,p.d.qpos[:3])
        yaw = math.degrees(math.atan2(rot[1,0],rot[0,0]))
        roll = math.degrees(math.atan2(rot[2,1],rot[2,2]))
        pitch = math.degrees(math.atan2(-rot[2,0],math.hypot(rot[0,0],rot[1,0])))
        gait = self.actor if self.vector_mode else self.gait
        moving = self.target or self.turn or self.side or gait.level or (self.actor and self.actor.active)
        status = self.terminal or ('paused' if self.paused else 'driving' if moving
                                   else 'stopped' if self.started else 'ready')
        extra = {}
        if self.navigation:
            extra['surfaces'] = self.world.surfaces
            if self.crossing:
                extra.update(self.crossing.snapshot(p.d),wheelContact=self.sensors.wheel_contact)
                if self.sensors.work_j is not None:
                    extra['workJ'] = self.sensors.work_j
            if self.sensors.landing is not None:
                extra['landing'] = self.sensors.landing.totals.copy()
            if self.sensors.energy is not None:
                extra['energy'] = self.sensors.energy.snapshot()
            if self.challenge=='jump' and not (self.sensor_policy and self.crossing):
                extra['jumpPhase'] = self.jump_phase
                extra['airborne'] = bool(self.p.d.ncon==0)
            extra['challenge'] = self.challenge if self.motion_kind else getattr(self.world,'challenge','off')
            t = self.sensors.motion_ticks*.002
            extra.update(motionSeed=self.motion_seed,motionKind=self.motion_kind,motionTime=t,
                         movers=[track.snapshot(t) for track in self.sensors.tracks])
            extra.update(navDepth=self.nav_depth,navDepthTime=self.nav_depth_time,
                         navDepthPose=self.nav_depth_pose,rearDepth=self.rear_depth,
                         rearDepthTime=self.rear_depth_time,rearDepthPose=self.rear_depth_pose)
        front,rear = gait.swing or bool(p.last[1]<-.05),gait.swing or bool(p.last[4]<-.05)
        if self.jumpFrame is not None or (self.crossing and self.crossing.frame is not None):
            front,rear = bool((p.last_legs[:2,2]<-.05).any()),bool((p.last_legs[2:,2]<-.05).any())
        if self.name in OFFROAD:
            # Match wheel loads to this pose even when the actor is reset.
            from .traction_policy import observe
            front = bool((p.last_legs[:2,2]<-.05).any())
            rear = bool((p.last_legs[2:,2]<-.05).any())
            extra = dict(pieces=self.world.pieces,
                         rocks=[dict(pos=row[:3].tolist(),quat=row[3:].tolist())
                                for row in p.d.qpos[23:].reshape(-1,7)],
                         quad=dict(lift=p.last_legs[:,2].tolist(),peakPitch=self.peak_pitch,
                                   force=(self.sense.loads if self.sense else
                                          [0.]*4 if self.sensor_policy else observe(p)[0]),
                                   assist=getattr(self.quad,"assist",[0.,0.]),
                                   correction=self.quad.correction if self.quad else [0.,0.],
                                   height=self.quad.height if self.quad else [0.]*4,
                                   valid=self.quad.valid if self.quad else [False]*4))
        if self.name=='stairs_80' and hasattr(self.grip,'in_recovery'):
            g=self.grip
            extra['recoveryControl']=dict(valid=g.checked,active=bool(g.in_recovery),
                risk=float(g.instability),capacity=float(g.capacity),
                landing=bool(getattr(g,'settle_release',False)),ready=getattr(g,'settle_ready',None),
                entries=g.entries,exits=g.exits,reentries=g.reentries)
            if hasattr(g,'advantages'):
                extra['recoveryControl'].update(values=g.advantages,choice=g.mix,
                    deciding=bool(g.in_recovery and g.settle_age>1),lag=float(g.effect_lag))
                if hasattr(g,'allocation'):
                    extra['recoveryControl']['allocation']=g.allocation
                if hasattr(g,'horizons'):
                    extra['recoveryControl']['horizons']=g.horizons
                if hasattr(g,'blend_weights'):
                    extra['recoveryControl'].update(blendWeights=g.blend_weights,
                                                    tractionValues=g.traction_values)
                if hasattr(g,'chain_action'):
                    extra['recoveryControl'].update(chainAction=g.chain_action,frontPrediction=g.front_prediction,
                        chainValue=g.chain_value,ratePair=g.rate_pair,driveShare=g.drive_share)
                if hasattr(g,'delta_action'):
                    extra['recoveryControl'].update(deltaAction=g.delta_action,tractionStd=g.traction_std)
            elif hasattr(g,'effect_value'):
                extra['recoveryControl'].update(effect=g.effect_value,gain=g.effect_gain,
                                                lag=float(g.effect_lag))
        if self.sensor_policy or self.sense:
            extra['sensePose'] = self.sensors.travel.tolist()
            if self.sense:
                extra.update(senseMode=self.sense.mode,senseLoads=list(self.sense.loads))
        return dict(**extra,course=self.name,t=round((p.tick-START)*DT,3),x=x,y=y,z=z,
                    speed=self.sensors.forward_speed(rot),target=self.target,turn=self.turn,
                    side=self.side,stepping=bool(gait.level),vy=self.vy,yaw_rate=self.yaw_rate,
                    lateral_speed=self.sensors.lateral_speed(rot),gyro_z=float(p.d.qvel[5]),
                    boxes=getattr(self.world,'boxes',[]),
                    avoiding=bool(self.obstacle and self.request[0]>0. and not any(self.request[1:])),
                    stage=self.obstacle.last['stage'] if self.fused else '',
                    detected=bool(self.obstacle and self.obstacle.last['detected']),
                    pitch=pitch,roll=roll,yaw=yaw,
                    front=front,rear=rear,
                    status=status,poses=poses(p.d.qpos[:23]),
                    grid=self.frame if self.vector_mode else grid(self.driver.map),
                    dx=DX,dy=DY,profile=self.world.profile,width=self.width,
                    goal=self.goal,segments=getattr(self.world,'segments',[]))


class Full(Exception):
    pass


class Hub:
    def __init__(self,weights,max_sessions=6,*,stair_policy='axle'):
        self.weights,self.max_sessions = weights,max_sessions
        self.stair_policy = stair_policy
        self.sessions = {}
        self.lock = Lock()
        self.finished = Event()

    def dispatch(self,packet):
        token,name = validate(packet)
        with self.lock:
            now = monotonic()
            current = self.sessions.get(token)
            if current is None and len(self.sessions)>=self.max_sessions:
                idle = [key for key,s in self.sessions.items() if now-s.last_input>4.]
                if not idle:
                    raise Full
                del self.sessions[min(idle,key=lambda k:self.sessions[k].last_input)]
            if current is None or current.name!=name or packet.get('reset'):
                current = self.sessions[token] = Session(name,self.weights,challenge=packet.get('challenge','off'),
                                                       stair_policy=self.stair_policy,
                                                       motion_seed=packet.get('motionSeed',42),
                                                       people_react=packet.get('peopleReact',True))
            current.command(packet,monotonic())
            return current.snapshot()

    def run(self):
        deadline = monotonic()
        while not self.finished.is_set():
            now = monotonic()
            with self.lock:
                for key,s in tuple(self.sessions.items()):
                    age = now-s.last_input
                    if age>EXPIRE:
                        del self.sessions[key]
                    # A full-speed flat session needs over 2 s of simulated
                    # braking after a client disconnects. Don't freeze on the ramp.
                    elif s.started and age<TIMEOUT+(4. if s.name=='flat' else 1.5):
                        try:
                            s.step(now)
                        except Exception:
                            LOG.exception('Simulation stopped')
                            s.terminal = 'fallen'
            deadline = max(deadline+DT,monotonic())
            self.finished.wait(max(0.,deadline-monotonic()))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        super().setup()
        self.connection.settimeout(8.)

    def log_message(self,*args):
        pass

    def respond(self,status,payload,kind='application/json'):
        if kind=='application/json':
            payload = json.dumps(payload,allow_nan=False,separators=(',',':')).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        if kind=='application/json' and len(payload)>900 and 'gzip' in self.headers.get('Accept-Encoding',''):
            payload = gzip.compress(payload,compresslevel=1)
            self.send_header('Content-Encoding','gzip')
        if status>=400:
            self.close_connection = True
            self.send_header('Connection','close')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        if self.command!='HEAD':
            self.wfile.write(payload)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split('?',1)[0]
        if path=='/':
            self.respond(200,self.server.page,'text/html')
        elif path=='/api/config':
            self.respond(200,config())
        elif path=='/healthz':
            self.respond(200,{'ok':True})
        elif path=='/favicon.ico':
            self.respond(204,b'','image/x-icon')
        else:
            self.respond(404,{'error':'资源不存在'})

    def do_POST(self):
        if self.path.split('?',1)[0]!='/api/drive':
            return self.respond(404,{'error':'资源不存在'})
        if self.headers.get_content_type()!='application/json' or 'Transfer-Encoding' in self.headers:
            return self.respond(415,{'error':'需要 JSON 指令'})
        try:
            n = int(self.headers.get('Content-Length','0'))
            if not 0<n<=1024:
                raise ValueError()
            packet = json.loads(self.rfile.read(n))
            reply = self.server.hub.dispatch(packet)
        except (ValueError,RecursionError):
            return self.respond(400,{'error':'无效的驾驶指令'})
        except Full:
            return self.respond(503,{'error':'当前驾驶人数已满，请稍后重试'})
        self.respond(200,reply)


def serve(host,port,weights,max_sessions=6,*,open_browser=False,route=None,stair_policy='axle'):
    from .drive_ui import page
    visual()
    template(weights)
    with ThreadingHTTPServer((host,port),Handler) as server:
        server.page = page()
        server.hub = Hub(weights,max_sessions,stair_policy=stair_policy)
        clock = Thread(target=server.hub.run,daemon=True)
        clock.start()
        url = f'http://{host}:{server.server_port}/'
        if route:
            url += f'?route={route}'
        print(f'D1 simulator  {url}',flush=True)
        try:
            if open_browser:
                import webbrowser
                Thread(target=webbrowser.open_new_tab,args=(url,),daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.hub.finished.set()
            clock.join()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=7860)
    parser.add_argument('--weights',type=Path,default=WEIGHTS)
    parser.add_argument('--max-sessions',type=int,default=6)
    parser.add_argument('--route',choices=COURSES,help='Initial course for the browser')
    parser.add_argument('--stair-policy',choices=('axle','margin','margin-wheel','phase','feedback','settle','effect',
                                                  'split-value','balanced-value','conditional','conditional-raw',
                                                  'horizon','horizon-active','blend','chain','delta','sense','orbit','arc'),default='axle',
                        help='Stair controller for the native interactive driver')
    parser.add_argument('--open',action='store_true',help='Open the local viewer after loading assets')
    args = parser.parse_args()
    if not 0<=args.port<=65535 or not 1<=args.max_sessions<=32:
        parser.error('Invalid port or session limit')
    if args.open and args.host not in ('127.0.0.1','localhost'):
        parser.error('--open requires a local address')
    serve(args.host,args.port,args.weights,args.max_sessions,open_browser=args.open,route=args.route,
          stair_policy=args.stair_policy)
