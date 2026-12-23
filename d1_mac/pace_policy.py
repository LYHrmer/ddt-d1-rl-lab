"""50 Hz sensor feedback around the frozen perceptive PPO gait."""
import numpy as np
from .clear_policy import load_joint, SCHEMA as JOINT

SCHEMA = 'D1-pace-v1'
# Each row produces an additive command in rad, rad, rad/s per axle.
BOUNDS = np.array([.075, .145, 4.5, .105, .155, 4.5])
FEATURES = ('bias', 'command', 'speed_error', 'recent_speed_error', 'pitch', 'pitch_rate',
            'front_flex', 'rear_flex', 'previous_front', 'previous_rear', 'front_60ms', 'rear_60ms')
SHAPE = (6, len(FEATURES))
DIRECT_BOUNDS = np.array([.25, .40, 7.75, .25, .40, 6.40])
HEADS = ('feedback', 'hold', 'direct')


class PaceLift:
    def __init__(self, prior, weight, head='feedback'):
        if head not in HEADS:
            raise ValueError('Unknown feedback head')
        self.head = head
        if weight.shape != SHAPE or not np.isfinite(weight).all():
            raise ValueError('Invalid pace feedback weights')
        self.prior, self.weight = prior, weight
        self.reset()

    def reset(self):
        self.prior.reset()
        self.held = np.zeros(6)
        self.previous_plan = [None, None]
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
        out = self.control(ref, np.repeat(gate, 3), x)
        out[::3] = np.clip(out[::3], -.25, .25)
        out[1::3] = np.clip(out[1::3], -.40, .40)
        return out

    def control(self, ref, gate, x):
        if self.head == 'direct':
            # Keep the observed swing phase, remove the additive leg/wheel prior.
            return gate*DIRECT_BOUNDS*np.tanh(self.weight@x)
        if self.head == 'hold':
            # Decisions follow the camera track, not a world-coordinate stair ID.
            for axle, token in enumerate(self.prior.active_plan):
                if token is not None and token is not self.previous_plan[axle]:
                    sl = slice(axle*3, axle*3+3)
                    self.held[sl] = np.tanh(self.weight[sl]@x)
                    self.previous_plan[axle] = token
            return ref + gate*BOUNDS*self.held
        return ref + gate*BOUNDS*np.tanh(self.weight@x)


def load_pace(data, actor):
    if data['schema'].item() != SCHEMA:
        raise ValueError('Unexpected pace schema')
    prior = load_joint(dict(data) | dict(schema=np.array(JOINT)), actor)
    return PaceLift(prior, data['pace'], data['head'].item() if 'head' in data else 'feedback')
