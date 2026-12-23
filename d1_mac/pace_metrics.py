"""Scoring only. Separate pre-crossing riser contact from support on the tread."""
import math

import mujoco as mj

from .mixed_audit import MixedAudit, _Riser


class _PaceRiser(_Riser):
    def __init__(self, *args):
        super().__init__(*args)
        self.impulse = [0.] * 4
        self.margin = [None] * 4
        self.last_contact = [-1] * 4
        self.loaded_time = [0] * 4

    def update(self, j, x, z, flex, ms=None):
        # Contacts in this physics step have already been marked. Keep the
        # final uncontaminated sample, even if the wheel subsequently bounces.
        if self.cross_ms[j] is not None:
            return
        if self.touch[j] is None and x < self.x:
            self.margin[j] = float((z-self.top)*1000.)
        super().update(j, x, z, flex, ms)

    def detail(self, index):
        row = super().detail(index)
        for axle, pair in (('front', (0, 1)), ('rear', (2, 3))):
            crossed = all(self.cross_ms[j] is not None for j in pair)
            free = crossed and all(self.touch[j] is None or self.touch[j] >= self.cross_ms[j]
                                   for j in pair)
            margins = [self.margin[j] for j in pair
                       if self.touch[j] is not None or self.cross_ms[j] is not None]
            row[axle+'_free'] = int(free)
            row[axle+'_impulse_ns'] = sum(self.impulse[j] for j in pair)
            # Mean of the two wheels, not the span from first touch to last crossing.
            row[axle+'_precontact_ms'] = sum(self.loaded_time[j] for j in pair)/2.
            row[axle+'_margin_mm'] = min(margins) if len(margins)==2 and None not in margins else None
        return row


class PaceAudit(MixedAudit):
    """Log both travel windows from interpolated first forward crossings of base x.

    stair_mps covers the first to last leading edge. traverse_s includes
    25 cm of run-in and run-out. An unfinished window is never counted as fast.
    """
    riser_type = _PaceRiser

    def __init__(self, p, edges, brake_tick):
        super().__init__(p, edges, brake_tick)
        self.last_x = float(p.d.qpos[0])
        self.marks = ()
        if self.stairs:
            start, end = self.stairs[0].x, self.stairs[-1].x
            self.marks = (start-.25, start, end, end+.25)
        self.times = [0. if m == self.last_x else None for m in self.marks if m <= self.last_x]
        self.command = None  # Assign the driving command once, before rollout.
        self.squared_error = 0.
        self.min_speed, self.max_speed = math.inf, -math.inf

    def pre_contact(self, p, i, step, j):
        # Each solver contact contributes its own normal impulse. Force is
        # expressed in the contact frame, so geom order does not affect it.
        mj.mj_contactForce(p.m, p.d, i, self.force)
        step.impulse[j] += max(0., float(self.force[0])) * .002
        if self.force[0] >= 1. and step.last_contact[j] != self.count:
            step.loaded_time[j] += 2
            step.last_contact[j] = self.count

    def record(self, p, action):
        if len(self.times) < len(self.marks):
            # Unlike geom_xpos and contacts, qpos already includes the step.
            x = float(p.d.qpos[0])
            while len(self.times) < len(self.marks):
                mark = self.marks[len(self.times)]
                if not self.last_x < mark <= x:
                    break
                self.times.append(.002*(self.count + (mark-self.last_x)/(x-self.last_x)))
            if self.times and self.times[0] is not None:
                # Integrate the exact fraction of each 2 ms segment inside
                # the time window, including any stalls and reversals.
                left = max(.002*self.count, self.times[0])
                right = self.times[3] if len(self.times) == 4 else .002*(self.count+1)
                if right > left:
                    v = (x-self.last_x)/.002
                    self.min_speed = min(self.min_speed, v)
                    self.max_speed = max(self.max_speed, v)
                    if self.command is not None:
                        self.squared_error += (v-self.command)**2 * (right-left)
            self.last_x = x
        super().record(p, action)

    def metrics(self, p, term):
        row = super().metrics(p, term)
        row['stair_mps'] = row['traverse_s'] = None
        row['traverse_mps'] = row['traverse_rmse_mps'] = None
        row['traverse_min_mps'] = row['traverse_max_mps'] = None
        if len(self.times) >= 3 and self.times[1] is not None and self.times[2] > self.times[1]:
            row['stair_mps'] = (self.marks[2]-self.marks[1])/(self.times[2]-self.times[1])
        if len(self.times) == 4 and self.times[0] is not None:
            dt = self.times[3] - self.times[0]
            row['traverse_s'] = dt
            row['traverse_mps'] = (self.marks[3]-self.marks[0])/dt
            row['traverse_min_mps'] = self.min_speed
            row['traverse_max_mps'] = self.max_speed
            if self.command is not None:
                row['traverse_rmse_mps'] = math.sqrt(self.squared_error/dt)
        return row
