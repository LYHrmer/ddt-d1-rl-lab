"""Shared action primitives for learning and deploying a conditional wheel policy."""
from .grip_split_value import Channels, DRIVE, ROOT as PREVIOUS

ROOT = PREVIOUS.parent / 'stair_conditional'
LABELS = ('保留', '双轴', '偏前轴', '偏后轴')
# Signed *additional* wheel demand before the contact, slip and authority factors.
GAINS = ((0., 0.), (1., 1.), (1.75, .25), (.25, 1.75))
ARMS = tuple((p, a) for p in range(2) for a in range(len(GAINS)))


class Allocation(Channels):
    def clear_settle(self):
        super().clear_settle()
        self.mode = 0

    @property
    def allocation(self):
        return LABELS[self.mode]

    def choose_channels(self, obs):
        pose, self.mode = self.select(obs)
        return float(pose), float(self.mode != 0)

    def shape_response(self, on, u, x, angle, gyro, error):
        # Channels calculates the exact original residual from available
        # authority each tick. Reweight only the added portion, never the PD
        # feedback. The parent still masks contacts and clips the final command.
        wheels = self.phase_filter[DRIVE]
        super().shape_response(on, u, x, angle, gyro, error)
        if not on or self.settle_age == 1:
            self.mode = 0
        elif self.mode >= 2:
            for i, j in enumerate(DRIVE):
                self.phase_filter[j] = wheels[i] + GAINS[self.mode][i] * (self.phase_filter[j] - wheels[i])


class Probe(Allocation):
    branch = None
    first = None

    def select(self, obs):
        if self.branch is None:
            return 0, 0
        action, self.branch = self.branch, None
        self.first = obs
        return action
