"""Ground truth for scoring only. The controller must never consult this object."""
import math

import mujoco as mj
import numpy as np

from .step_env import R


class _Riser:
    """Events keyed by wheel, in the model's FL FR RL RR order."""
    def __init__(self, x, top, base, first):
        self.x, self.top, self.base = x, top, base
        self.armed = [first]*4
        self.released = [first]*4
        self.touch = [None]*4
        self.loaded = [None]*4
        self.clearance = [None]*4
        self.cross_ms = [None]*4
        self.support = [0, 0]
        self.longest = [0, 0]
        self.last_support = [-4, -4]
        self.flex = [0.]*4
        self.air = [0]*4
        self.peak_air = [0]*4
        self.command_air = [0]*4
        self.peak_command_air = [0]*4
        self.peak = [0.]*4

    def support_sample(self, mask, ms):
        # Both wheels on the same tread in the same physics step. Multiple
        # contact points on one wheel still count as a single 2 ms sample.
        for axle, pair in enumerate((3, 12)):
            if mask & pair == pair:
                self.support[axle] = (self.support[axle]+2 if ms == self.last_support[axle]+2 else 2)
                self.last_support[axle] = ms
                self.longest[axle] = max(self.longest[axle], self.support[axle])

    def update(self, j, x, z, flex, ms=None):
        if self.clearance[j] is not None:
            return
        if x >= self.x:
            self.cross_ms[j] = ms
            self.clearance[j] = float((z-self.top)*1000.)
            return
        # On subsequent stairs, first require actual support on the previous
        # tread. A continuous flight over two risers is not two active lifts.
        if self.armed[j] and flex <= .05:
            self.released[j] = True
        if (not self.armed[j] or self.touch[j] is not None or x < self.x-.28):
            self.air[j] = self.command_air[j] = 0
            return
        dz = float(z-self.base)
        self.peak[j] = max(self.peak[j], dz)
        if self.released[j]:
            self.flex[j] = max(self.flex[j], float(flex))
        # The commanded flexion must precede or accompany the scored flight.
        self.air[j] = self.air[j]+2 if dz > .010 else 0
        self.command_air[j] = self.command_air[j]+2 if dz > .010 and self.flex[j] > .05 else 0
        self.peak_command_air[j] = max(self.peak_command_air[j],self.command_air[j])
        self.peak_air[j] = max(self.peak_air[j], self.air[j])

    def detail(self, index):
        result = dict(step=index+1, edge_m=self.x, rise_mm=1000*(self.top-self.base))
        for prefix, idx in [('front_',slice(0,2)),('rear_',slice(2,4))]:
            hit, loaded, clear = self.touch[idx], self.loaded[idx], self.clearance[idx]
            result[prefix+'first_ms'] = min(hit) if None not in hit else None
            result[prefix+'loaded_ms'] = max(loaded) if None not in loaded else None
            result[prefix+'pre_mm'] = min(self.peak[idx])*1000.
            result[prefix+'air_ms'] = min(self.peak_air[idx])
            result[prefix+'command_air_ms'] = min(self.peak_command_air[idx])
            result[prefix+'flex_rad'] = min(self.flex[idx])
            result[prefix+'commanded'] = int(min(self.flex[idx]) > .05)
            result[prefix+'edge_mm'] = min(clear) if None not in clear else None
            result[prefix+'edge_ms'] = self.cross_ms[idx][clear.index(min(clear))] if None not in clear else None
            result[prefix+'support_ms'] = self.longest[idx.start//2]
            result[prefix+'active'] = int(min(self.peak_command_air[idx]) >= 20)
        result['active'] = int(min(self.peak_command_air) >= 20)
        result['crossed'] = int(None not in self.clearance)
        return result


class MixedAudit:
    """500 Hz post-step callback for an increasing sequence of ascending boxes.

    edges contains (leading x, absolute top z) pairs in metres. Terrain names
    are platform_0, platform_1, ... . No edges means a no-riser control.
    """
    riser_type = _Riser
    pre_contact = None
    tread_contact = None

    def __init__(self, p, edges, brake_tick):
        if not math.isclose(p.m.opt.timestep,.002):
            raise ValueError('MixedAudit requires 500 Hz physics')
        self.terrain = set(p.ids.terrain_geoms)
        self.wheels = {w:j for j,w in enumerate(p.w)}
        self.stairs, self.platforms = [], {}
        base, last_x = 0., -math.inf
        for i,(x,z) in enumerate(edges):
            if not (x > last_x and z > base and math.isfinite(x) and math.isfinite(z)):
                raise ValueError('Expected strictly ascending edges')
            geom = p.m.geom(f'platform_{i}').id
            self.platforms[geom] = i
            self.stairs.append(self.riser_type(float(x),float(z),base,i==0))
            base,last_x = float(z),float(x)
        self.force = np.empty(6)
        self.count = self.run = self.longest = 0
        self.bad = False
        self.pitch = self.roll = 0.
        self.brake_tick = brake_tick
        self.park, self.detail = [], []

    def record(self,p,action):
        d = p.d
        # Contacts and geom_xpos are left at the beginning of the 2 ms step.
        ms = self.count*2
        self.count += 1
        on = [False]*4
        support = {}
        self.pitch = max(self.pitch, abs(p.pitch()))
        self.roll = max(self.roll, abs(math.atan2(d.xmat[p.b,7], d.xmat[p.b,8])))
        for i,c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a,b = int(c.geom1),int(c.geom2)
            if a in self.terrain:
                a,b = b,a
            if b not in self.terrain or a in self.terrain:
                continue
            if a not in self.wheels:
                self.bad = True
                continue
            k = self.platforms.get(b)
            if k is None:
                continue
            j = self.wheels[a]
            step = self.stairs[k]
            if step.touch[j] is None:
                step.touch[j] = ms
            if self.pre_contact is not None and step.cross_ms[j] is None and d.geom_xpos[a,0] < step.x:
                self.pre_contact(p, i, step, j)
            if (abs(c.frame[2]) < .7 or abs(c.pos[2]-step.top) > .010 or
                    d.geom_xpos[a,0] < step.x):
                continue
            mj.mj_contactForce(p.m,d,i,self.force)
            if self.force[0] < 1.:
                continue
            if self.tread_contact is not None:
                self.tread_contact(ms,c,a,j)
            support[k] = support.get(k, 0) | (1 << j)
            if step.loaded[j] is None:
                step.loaded[j] = ms
            if k+1 == len(self.stairs):
                on[j] = True
            else:
                self.stairs[k+1].armed[j] = True
        for k,mask in support.items():
            self.stairs[k].support_sample(mask, ms)
        self.run = self.run+2 if all(on) else 0
        self.longest = max(self.longest,self.run)
        for j,w in enumerate(p.w):
            x,z = d.geom_xpos[w,0], d.geom_xpos[w,2]-R
            for step in self.stairs:
                step.update(j,x,z,-action[4*j+2],ms)
        if p.tick >= self.brake_tick:
            self.park.append((d.qpos[0],d.qvel[0],d.qvel[1]))

    def metrics(self,p,term):
        clean = (not term and not self.bad and not np.any(p.d.warning.number)
                 and self.count == 10*p.tick and self.count > 0)
        rear = float(min(p.d.geom_xpos[p.w,0]))
        self.detail = [s.detail(i) for i,s in enumerate(self.stairs)]
        for row in self.detail:
            row['passed'] = int(row['crossed'] and rear > row['edge_m'])
        passed = sum(r['passed'] for r in self.detail)
        active = sum(r['active'] for r in self.detail)
        complete = clean and (not self.stairs or
                    (passed==len(self.stairs) and rear>self.stairs[-1].x+.30 and self.longest>=100))
        roll = peak = None
        if len(self.park)>=250:
            x,v,y = np.array(self.park).T
            roll = float(max(np.maximum.accumulate(x)-x)*1000)
            peak = float(np.hypot(v[-250:],y[-250:]).max())
        park = complete and roll is not None and roll<=10. and peak<=.05
        return dict(clean=int(clean),term=int(term),nonwheel=int(self.bad),
                    max_pitch_deg=math.degrees(self.pitch),max_roll_deg=math.degrees(self.roll),x_end=float(p.d.qpos[0]),
                    rollback_mm=roll,stop_peak=peak,sustained_ms=self.longest,
                    complete=int(complete),park_pass=int(park),steps_passed=passed,
                    steps_active=active,active_pass=int(park and 0<active==len(self.stairs)))
