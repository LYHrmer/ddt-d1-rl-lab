"""PPO timing adapter with an optional D435 rear-calf gain fitted in simulation."""
import numpy as np

from .mixed import Driver
from task_a.tools.d1g2_taska_timing import TimedLift, TimingPolicy


def scaled_actor(actor, gain, slope=0.):
    # The P1 rear calf reference peaks at .32 rad. Keep its correction within .40 rad.
    if not .8 <= gain <= 1.25 or not np.isfinite(slope):
        raise ValueError('Invalid rear calf gain')

    def predict(obs):
        # P1 encodes the forward command in float32. Anchor the gain at 0.60 m/s.
        scale = gain + slope*float(obs[0]-np.float32(.60)) if slope else gain
        result = actor(obs).astype(float)
        result[4] *= min(1.25, max(.8, scale))
        return result
    return predict


class TimingDriver(Driver):
    def __init__(self, seed, weights, *, d435=False):
        super().__init__(seed, d435=d435)
        policy = TimingPolicy(weights)
        actor = self.lift.actor
        if d435:
            with np.load(weights, allow_pickle=False) as data:
                if 'rear_calf_gain' in data:
                    actor = scaled_actor(actor, data['rear_calf_gain'].item(),
                                         float(data.get('rear_calf_slope', 0.)))
        self.lift = TimedLift(actor, policy)
