"""50 Hz sensor feedback around the frozen perceptive PPO gait."""
import numpy as np
from .clear_policy import load_joint, SCHEMA as JOINT

SCHEMA = 'D1-pace-v1'
# Each row produces an additive command in rad, rad, rad/s per axle.
BOUNDS = np.array([.075, .145, 4.5, .105, .155, 4.5])
FEATURES = ('bias', 'command', 'speed_error', 'recent_speed_error', 'pitch', 'pitch_rate',
            'front_flex', 'rear_flex', 'previous_front', 'previous_rear', 'front_60ms', 'rear_60ms')
SHAPE = (6, len(FEATURES))


class PaceLift:
    def __init__(self, prior, weight):
        if weight.shape != SHAPE or not np.isfinite(weight).all():
            raise ValueError('Invalid pace feedback weights')
        self.prior, self.weight = prior, weight
        self.reset()

    def reset(self):
        self.prior.reset()
        self.inertial = 0.
        self.history = [(0., 0., 0.)]*3

    def step(self, body, wheel, edges):
        if body[0] <= 0.:
            self.reset()
            return np.zeros(6)
        ref = self.prior.step(body, wheel, edges)
        f, r = ref[1]/.24, ref[4]/.32
        err = (float(body[0])-self.inertial)*3.
        old_f, old_r, old_err = self.history.pop(0)
        last_f, last_r, _ = self.history[-1]
        self.history.append((f, r, err))
        if not np.any(ref):
            return ref
        x = np.clip([1., (body[0]-.65)*5., err, old_err, body[3]*.6, body[4]*2.,
                     f, r, last_f, last_r, old_f, old_r], -1.5, 1.5)
        # Smoothly fade each axle correction with the prior's action envelope.
        # This limits corrections to visually initiated swings, including their return.
        gate = np.minimum(1., np.abs(ref[2::3]) / (3.25, 1.90))
        out = ref + np.repeat(gate, 3)*BOUNDS*np.tanh(self.weight@x)
        out[::3] = np.clip(out[::3], -.25, .25)
        out[1::3] = np.clip(out[1::3], -.40, .40)
        return out


def load_pace(data, actor):
    if data['schema'].item() != SCHEMA:
        raise ValueError('Unexpected pace schema')
    prior = load_joint(dict(data) | dict(schema=np.array(JOINT)), actor)
    return PaceLift(prior, data['pace'])
