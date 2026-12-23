"""Per-edge residual control on a frozen D435 / P1 policy.

Only sensor-derived features are inputs. Keep a plan attached to its estimated
edge as it enters the camera blind zone. Start with exact baseline dynamics.
"""
import numpy as np
from . import atec_bridge  # Configure the sibling ATEC checkout before importing its policy.
from task_a.tools.d1g2_taska_timing import (FEATURES, NORM, OFFSETS, SHAPE, TARGETS,
                                             features)

SCHEMA = 'D1-clearance-ppo-v1'
ACTIONS = ('front_trigger', 'rear_trigger', 'front_calf', 'rear_calf')
# Bounded corrections in trigger latent units followed by fractional P1 gains.
BOUNDS = np.array([.060, .075, .045, .090])
SHAPE_W = (len(ACTIONS), FEATURES+1)


def residual(obs, action):
    # Learn a speed-dependent correction to the validated low-speed controller.
    # obs[0] is the normalized command, not a speed measured from the simulator.
    speed = .625 + obs[0]/5.
    scale = min(1., max(0., (speed-.60)/.15))
    return scale*BOUNDS*np.tanh(action)


class JointLift:
    """Execute both axles' trigger and gain decisions from one Gaussian action."""
    max_rise = .055

    def __init__(self, actor, timing, predict):
        self.actor, self.timing, self.predict = actor, timing, predict
        self.action_log = None
        self.reset()

    def reset(self):
        self.last = np.zeros(6)
        self.plans = []
        self.active_plan = [None, None]

    def step(self, body, wheel, edges):
        if body[0] <= 0.:
            self.reset()
            return self.last
        planned = []
        for i, (d, rise) in enumerate(edges):
            if d > .62 or not .034 <= rise <= self.max_rise:
                continue
            match = next((p for p in self.plans if abs(p[0]-d) < .085), None)
            if match is None:
                obs = features(body, edges, i)
                action = self.predict(np.append(obs, 1.), d)
                change = residual(obs, action)
                base = self.timing(obs)
                trigger = .16+.08*np.tanh(base+change[:2])
                if self.action_log is not None:
                    row = dict(distance=d)
                    for j, axle in enumerate(('front','rear')):
                        shift = np.tanh(base[j]+change[j])-np.tanh(base[j])
                        row[axle+'_trigger_correction_mm'] = float(80*shift)
                        row[axle+'_gain_correction_pct'] = float(100*change[2+j])
                    self.action_log.append(row)
                gain = 1.+change[2:]
                if hasattr(self,'adapt'):
                    trigger,gain = self.adapt(obs,trigger,gain)
                if hasattr(self,'refine'):
                    trigger,gain = self.refine(d,obs,trigger,gain)
            else:
                trigger, gain = match[2:]
            planned.append((d, rise, trigger, gain))
        self.plans = planned
        # Preserve the ATEC swing prior, P1 observation, order and wheel speeds.
        delta = np.zeros(6)
        used = [False, False]
        self.active_plan = [None, None]
        for d, rise, trigger, gain in planned:
            phase = d-OFFSETS-trigger
            a = np.clip(.5+(SHAPE-phase[:,None])/.025, 0., 1.)
            ref = np.einsum('ij,ijk->ik', a[:,:-1]-a[:,1:], TARGETS).ravel()
            if not np.any(ref):
                continue
            obs = np.concatenate((body, [wheel,np.clip(2*d,-1.,1.),25.*rise,1.],
                                  ref/NORM, self.last/NORM)).astype('f')
            action = ref*self.actor(obs)
            action[1::3] = np.clip(action[1::3]*gain, -.40, .40)
            for axle in (0,1):
                sl = slice(3*axle,3*axle+3)
                if not used[axle] and np.any(ref[sl]):
                    delta[sl] = action[sl]
                    used[axle] = True
                    self.active_plan[axle] = trigger
        self.last = delta
        return delta


def load_joint(data, actor):
    weight, bias, policy = (data[k] for k in ('weight','bias','residual'))
    if data['schema'].item() != SCHEMA or policy.shape != SHAPE_W or (
            weight.shape != (2, FEATURES) or bias.shape != (2,) or
            not all(np.isfinite(v).all() for v in (weight, bias, policy))):
        raise ValueError('Invalid joint timing and amplitude policy')
    return JointLift(actor, lambda x: weight@x+bias, lambda x, distance: policy@x)
