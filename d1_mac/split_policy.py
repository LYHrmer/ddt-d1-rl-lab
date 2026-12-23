"""Independent visual wheel regulator and residual leg controller at 50 Hz."""
from pathlib import Path

import numpy as np

from .clear_policy import SCHEMA as JOINT, load_joint
from .pace_policy import BOUNDS, FEATURES, PaceLift

SCHEMA = 'D1-split-v1'
BASELINE = Path(__file__).parent/'results/pace/pace.npz'
LEGS = [0, 1, 3, 4]
DRIVE = ('bias', 'command', 'error', 'filtered_error', 'accel', 'pitch', 'pitch_rate',
         'approach', 'front', 'rear', 'leaving', 'base_excess')
TIMING = ('bias', 'command', 'preceding', 'following')
SHAPES = ((2, len(DRIVE)), (4, len(FEATURES)), (2, len(TIMING)))
SIZES = [int(np.prod(shape)) for shape in SHAPES]


def initial():
    # Start from the validated leg rows. No wheel row or swing boost is inherited.
    with np.load(BASELINE, allow_pickle=False) as f:
        legs = f['pace'][LEGS]
    wheel = np.zeros(SHAPES[0])
    wheel[:, :4] = [[.18, .04, .19, .09], [-.16, .04, .19, .09]]
    wheel[:, 7] = .16
    plan = np.array([[0., 0., 0., 0.], [-.26, .36, 0., 0.]])
    return np.concatenate([wheel.ravel(), legs.ravel(), plan.ravel()])


def unpack(weight):
    if weight.shape != (sum(SIZES),) or not np.isfinite(weight).all():
        raise ValueError('Invalid split policy')
    return tuple(w.reshape(s) for w,s in zip(np.split(weight, np.cumsum(SIZES)[:-1]), SHAPES))


class SplitLift(PaceLift):
    """Actuators share measurements and dynamics, but neither head writes the other."""
    max_rise = .055

    def __init__(self, prior, weight):
        self.prior, self.weight = prior, weight
        self.base_timing = prior.timing
        prior.timing = self.timing
        self.reset()

    @property
    def weight(self):
        return self._weight

    @weight.setter
    def weight(self, w):
        self.wheel, self.legs, self.plan = unpack(w)
        self._weight = w

    def timing(self, obs):
        # Apply one bounded latent shift at the first camera confirmation.
        return self.base_timing(obs) + .4*np.tanh(self.plan @ [1., obs[0], obs[2], obs[3]])

    def reset(self):
        super().reset()
        self.ema = self.previous_error = 0.

    def control(self, ref, gate, x):
        # The frozen template supplies phase and amplitude for the leg residual only.
        result = np.zeros(6)
        result[LEGS] = ref[LEGS]+gate[LEGS]*BOUNDS[LEGS]*np.tanh(self.legs @ x)
        return result

    def drive(self, body, base, edges):
        """Use confirmed camera tracks and proprioception, never a leg output."""
        cmd = float(body[0])
        err = cmd - self.inertial
        self.ema += .15*(err-self.ema)
        change = self.previous_error-err
        self.previous_error = err
        visible = [d for d,h in edges if -.38 <= d <= .44 and .034 <= h <= self.max_rise]
        if not visible:
            return 0.
        near, far = min(visible), max(visible)
        gate = min(1., (.44-near)/.08, (far+.38)/.08)
        front = max(0., 1.-min(abs(d-.22) for d in visible)/.10)
        rear = max(0., 1.-min(abs(d+.14) for d in visible)/.10)
        x = np.clip([1., (cmd-.625)*5., err*5., self.ema*7., change*9.,
                     body[3]*.6, body[4]*2., max(0., (near-.07)*5.), front, rear,
                     (-.04-far)*5., (base-.689*cmd-.019)*7.], -1.5, 1.5)
        return 5.*gate*np.tanh(self.wheel @ x)

    def step(self, body, wheel, edges):
        action = super().step(body, wheel, edges)
        if body[0] > 0:
            # Keep the P1 reference history private even on a zero leg sample.
            action = action.copy()
            action[2::3] = self.drive(body, wheel, edges)
        return action


def save(path, weight):
    drive, legs, timing = unpack(weight)
    with np.load(BASELINE, allow_pickle=False) as f:
        payload = {k:f[k] for k in f.files if k not in ('pace', 'schema', 'head')}
    np.savez(path, schema=SCHEMA, drive=drive, legs=legs, timing=timing, **payload)


def load_split(data, actor):
    if data['schema'].item() != SCHEMA:
        raise ValueError('Unexpected split schema')
    arrays = [data[k] for k in ('drive', 'legs', 'timing')]
    if tuple(a.shape for a in arrays) != SHAPES:
        raise ValueError('Invalid split head dimensions')
    prior = load_joint(dict(data) | dict(schema=np.array(JOINT)), actor)
    return SplitLift(prior, np.concatenate([a.ravel() for a in arrays]))
