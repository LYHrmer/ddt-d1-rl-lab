"""P1: PPO modulates six phase-dependent residuals on a frozen P0 base.

The prior specifies timing and a direction for each channel. A zero policy
generates zero correction. Only reward/evaluation use world positions.
"""
import gymnasium as gym
import numpy as np

from d1_gpu_lab import assets
from d1_gpu_lab.map_geometry import (SAMPLE_TICKS, DELAY_TICKS, DEPTH_ORIGIN,
                                     DEPTH_DIRECTIONS, RAY_MAX)
from .step_env import Plant, scene, DT, START, EDGE, R, ZERO

RAYS = np.array(DEPTH_DIRECTIONS)
# Rough nominal wheel center offsets. One forward approach on level ground.
OFFSET = np.array([.17, -.205])
# Per axle: prepare, retract, settle and end. Distances are in metres.
BREAKS = np.array([[.190, .145, -.020, -.095], [.250, .150, .065, .005]])
# For each phase: thigh, calf (rad), wheel (rad/s). Simulation prior only.
DIRECTION = np.array([[[-.10,.20,3.25], [0.,-.24,3.25], [.03,-.06,3.25]],
                      [[-.10,.20,1.9], [.14,-.32,1.9], [.05,-.10,1.9]]])
NORM = np.array([.10,.24,3.25,.14,.32,1.9])


class EdgeTracker:
    """Find a single up-step from delayed rays, then propagate with odometry."""
    def __init__(self, blackout=False):
        self.blackout = blackout
        self.travel = 0.
        self.fixes = []
        self.pending = None
        self.anchor = None
        self.height = 0.
        self.last_v = 0.
        self.first = None
        self.last_sample = None

    @property
    def distance(self):
        return self.anchor-self.travel if self.anchor is not None else 2.

    def capture(self, p):
        if self.blackout:
            return None
        ranges = assets.cpu_depth_rays(p.m, p.d)
        # IMU attitude levels the cloud. No world position, base speed,
        # geom ID, ray hit label or true floor elevation enters edge fitting.
        points = (DEPTH_ORIGIN+ranges[:,None]*RAYS) @ p.d.xmat[p.b].reshape(3,3).T
        points = points[ranges < RAY_MAX]
        if len(points) < 8:
            return None
        z = points[:,2]-points[:,2].min()
        height = float(z.max())
        if not .025 < height < .065:
            return None
        low = points[z < .0005, 0]
        high = points[z > height-.0005, 0]
        face = points[(z >= .0005) & (z <= height-.0005), 0]
        if len(low) < 2 or len(high) < 2 or not len(face):
            return None
        edge = float(np.median(face))
        if not low.max()-.002 <= edge <= high.min()+.002:
            return None
        return (p.tick, self.travel+edge, height)

    def update(self, p):
        if p.tick:
            v = p.v
            if self.anchor is not None and -.25 < self.distance < .38:
                # Prefer the axle supporting the body during each swing.
                support_v = p.axle_v[int(self.distance > .065)]
                v = float(np.clip(support_v, self.last_v-.10, self.last_v+.10))
            self.travel += (v+self.last_v)*(.5*DT)
            self.last_v = v
        if self.pending is not None and p.tick-self.pending[0] >= DELAY_TICKS:
            t, pos, h = self.pending
            self.pending = None
            self.fixes = (self.fixes+[(pos, h)])[-4:]
            if len(self.fixes) >= 2:
                self.anchor, self.height = np.median(self.fixes, axis=0)
                self.last_sample = t
                if self.first is None:
                    self.first = p.tick
        # Once the sensor passes the edge, don't reinterpret landing as another step.
        if p.tick % SAMPLE_TICKS == 0 and self.distance > .42:
            self.pending = self.capture(p)

    def phase(self, speed):
        s = self.distance - OFFSET - .018 - .10*(speed-.95)
        crossed = np.clip(.5 + (BREAKS-s[:,None])/.025, 0., 1.)
        weights = crossed[:,:-1] - crossed[:,1:]
        return np.einsum('ij,ijk->ik', weights, DIRECTION).ravel()


class Controller:
    def __init__(self, p, base, blackout=False):
        self.p, self.base = p, base
        self.tracker = EdgeTracker(blackout)

    def observe(self, cmd):
        p, tr = self.p, self.tracker
        tr.update(p)
        body = p.base_obs(cmd)
        self.wheel = p.base_action(cmd, float(self.base(body)[0]))
        self.ref = tr.phase(cmd) if cmd else ZERO
        return np.concatenate((body, [self.wheel, np.clip(tr.distance*2,-1.,1.),
                                       tr.height*25., float(tr.anchor is not None)],
                               self.ref/NORM, p.last/NORM)).astype('f')

    def correction(self, action):
        return self.ref * np.clip(action, -1., 1.)


class LiftEnv(gym.Env):
    """Train on short full approaches. Evaluation also tests cruise and stopping."""
    controller_type = Controller
    speed_range = (.74, 1.16)
    start_range = (1.27, 1.70)
    max_ticks = 150

    def __init__(self, base, focus=False):
        self.focus = focus
        self.p, self.base = Plant(scene()), base
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (6,), dtype=np.float32)

    @property
    def cmd(self):
        return self.speed if self.p.tick >= START else 0.

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.speed = self.np_random.uniform(*self.speed_range)
        self.p.reset(self.np_random.uniform(*self.start_range))
        self.controller = self.controller_type(self.p, self.base)
        self.crossed = np.zeros(2, bool)
        self.touched = [False,False]
        self.prior_lift = [0.,0.]
        self.furthest = self.p.d.qpos[0]
        return self.controller.observe(self.cmd), {}

    def step(self, action):
        p, c = self.p, self.controller
        residual = c.correction(action)
        failed = p.advance(c.wheel, residual)
        # Track the phase prior, reward actual pre-edge unloading and forward travel.
        active = np.abs(c.ref/NORM)
        reward = float(.65*(active*(1.-(action-.93)**2)).sum())
        x = p.d.qpos[0]
        reward += 5.*max(x-self.furthest, 0.)
        self.furthest = max(x, self.furthest)
        reward -= .1*abs(self.cmd-p.d.qvel[0]) + .35*abs(p.pitch())
        for k, w in enumerate((p.w[0],p.w[2])):
            dx = p.d.geom_xpos[w,0]-EDGE
            lift = p.d.geom_xpos[w,2]-R
            if -.105 < dx < -.025 and not self.crossed[k]:
                reward += .5*min(1., max(0., lift/.045))*max(0.,min(1.,p.d.qvel[0]))
            if self.focus:
                # Before the axle first touches the step, reward each incremental
                # gain in height only once. No credit for being raised by the edge.
                if dx > -.12:
                    for contact in p.d.contact:
                        if (p.ids.platform_geoms[0] in contact.geom and
                                (w in contact.geom or p.w[2*k+1] in contact.geom)):
                            self.touched[k] = True
                if -.14 < dx < -.078 and not self.touched[k]:
                    gain = max(0., min(.05,lift) - self.prior_lift[k])
                    self.prior_lift[k] += gain
                    reward += 60.*gain
            if dx>.06 and not self.crossed[k]:
                self.crossed[k] = True
                reward += 2.
        if self.focus:
            # Concentrate updates at both short preparation windows. The pulse
            # amplitude remains the agent's decision. Penalize missing leg targets.
            reward -= 2.*float((active*(1.-action)**2).sum())
        done = failed or x > EDGE+.65 or p.tick >= self.max_ticks
        reward += 3.*(x>EDGE+.65) - 8.*failed
        return c.observe(self.cmd), float(reward), bool(done), False, {}
