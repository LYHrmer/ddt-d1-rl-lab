"""Single-pass 500 Hz recorder for the two straight-stair rollout types.

Only the record callback changes. Use the ordinary metric implementations, contact
impulse accounting, landing thresholds, and active-lift state machine. A worker
can deepcopy the recorder between control ticks: it stores no MuJoCo views.
"""
import math

import mujoco as mj

from .confidence_train import TargetAudit
from .elevation_audit import StairAudit
from .split_audit import vertical_force
from .step_env import R


class _SinglePass:
    def __init__(self, p, edges, brake_tick):
        super().__init__(p, edges, brake_tick)
        self._next = [0]*4
        self._slope_end = len(self.stairs)-1
        self._remaining = 4*len(self.stairs)
        self._last_z = [None]*4

    def _advance_wheels(self, wheels, xyz, action, ms):
        # An edge can arm wheel j only on actual support past the preceding
        # edge. Until then its state is zero except for the last free margin.
        # Save that margin lazily at first touch or first crossing instead of
        # rewriting it for every wheel and every unobserved future edge.
        stairs, pending, last = self.stairs, self._next, self._last_z
        for j, w in enumerate(wheels):
            k = pending[j]
            if k > self._slope_end:
                continue
            x = xyz[w,0]
            z = xyz[w,2]-R
            flex = -action[4*j+2]
            while k <= self._slope_end:
                step = stairs[k]
                if x < step.x:
                    # _PaceRiser.update also writes the final free margin.
                    if step.armed[j]:
                        step.update(j,x,z,flex,ms)
                    break
                if step.touch[j] is None and last[j] is not None:
                    step.margin[j] = float((last[j]-step.top)*1000.)
                step.update(j,x,z,flex,ms)
                self._remaining -= 1
                k += 1
                pending[j] = k
            last[j] = z

    def record(self, p, action):
        d, tick = p.d, self.count
        ms = 2*tick
        xyz, body = d.geom_xpos, p.b
        if tick%10 == 0:
            self.positions[ms] = (float(d.xpos[body,0]),
                                  .5*float(xyz[p.w[2],0]+xyz[p.w[3],0]))
        if tick%10 == 9:
            self.xs.append(float(d.qpos[0]))
        # Same first-forward interpolation as PaceAudit. Use one duration for
        # the speed integral, LoadAudit and (on evaluation) SpeedAudit.
        dt = 0.
        times, marks = self.times, self.marks
        if len(times)<len(marks):
            x, prev = float(d.qpos[0]), self.last_x
            while len(times)<len(marks) and prev < marks[len(times)] <= x:
                times.append(.002*(tick+(marks[len(times)]-prev)/(x-prev)))
            if times and times[0] is not None:
                dt = (times[3] if len(times)==4 else .002*(tick+1))-max(.002*tick,times[0])
                if dt > 0.:
                    v = (x-prev)/.002
                    self.min_speed = min(self.min_speed,v)
                    self.max_speed = max(self.max_speed,v)
                    if self.command is not None:
                        self.squared_error += (v-self.command)**2 * dt
                    if self._save_speed:
                        self.samples.append((v,dt))
            self.last_x = x
        self.count += 1
        self.pitch = max(self.pitch,abs(p.pitch()))
        self.roll = max(self.roll,abs(math.atan2(d.xmat[body,7],d.xmat[body,8])))
        terrain, wheels, platforms = self.terrain, self.wheels, self.platforms
        support = {}
        if dt>0.:
            forces = [0.]*4
        for i,c in enumerate(d.contact):
            if c.efc_address<0:
                continue
            wheel, surface = int(c.geom1), int(c.geom2)
            if wheel in terrain:
                wheel, surface = surface, wheel
            if surface not in terrain or wheel in terrain:
                continue
            if wheel not in wheels:
                self.bad = True
                continue
            k, j = platforms.get(surface), wheels[wheel]
            if k is None:
                if dt<=0.:
                    continue
                mj.mj_contactForce(p.m,d,i,self.force)
            else:
                step = self.stairs[k]
                if step.touch[j] is None:
                    step.touch[j] = ms
                    if step.cross_ms[j] is None and self._last_z[j] is not None:
                        step.margin[j] = float((self._last_z[j]-step.top)*1000.)
                before = xyz[wheel,0]<step.x
                tread = not before and abs(c.frame[2])>=.7 and abs(c.pos[2]-step.top)<=.010
                if before and step.cross_ms[j] is None:
                    # FrontAudit -> SupportAudit -> PaceAudit fills self.force.
                    self.pre_contact(p,i,step,j)
                elif tread or dt>0.:
                    mj.mj_contactForce(p.m,d,i,self.force)
                else:
                    continue
                if tread and self.force[0]>=1.:
                    if self.tread_contact is not None:
                        self.tread_contact(ms,c,wheel,j)
                    support[k] = support.get(k,0) | (1<<j)
                    if step.loaded[j] is None:
                        step.loaded[j] = ms
                    if k < self._slope_end:
                        self.stairs[k+1].armed[j] = True
            if dt>0.:
                fz = max(0.,vertical_force(c,self.force,wheel))
                forces[j] += fz
                if k is None:
                    self.ground += fz*dt
        if dt>0.:
            self.duration += dt
            for j,fz in enumerate(forces):
                self.loads[j] += fz*dt
            self.instant_gap += abs(forces[0]+forces[1]-forces[2]-forces[3])*dt
        for k,mask in support.items():
            self.stairs[k].support_sample(mask,ms)
        self.run = self.run+2 if support.get(self._slope_end)==15 else 0
        self.longest = max(self.longest,self.run)
        if self._remaining:
            self._advance_wheels(p.w,xyz,action,ms)
        if p.tick>=self.brake_tick:
            self.park.append((d.qpos[0],d.qvel[0],d.qvel[1]))


class _Training(_SinglePass,TargetAudit):
    _save_speed = False


class _Evaluation(_SinglePass,StairAudit):
    _save_speed = True


def fast_audit(audit_type):
    """Only fuse the known callback sets. Never discard a subclass's own hooks."""
    return {TargetAudit:_Training, StairAudit:_Evaluation}.get(audit_type,audit_type)
