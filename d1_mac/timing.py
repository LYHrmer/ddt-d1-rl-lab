"""PPO timing adapter with an optional D435 rear-calf gain fitted in simulation."""
import numpy as np

from .mixed import Driver
from task_a.tools.d1g2_taska_timing import TimedLift, TimingPolicy


def scaled_actor(actor, gain, slope=0., low_slope=None):
    # The P1 rear calf reference peaks at .32 rad. Keep its correction within .40 rad.
    if low_slope is None:
        low_slope = slope
    if not .8 <= gain <= 1.25 or not np.isfinite([slope, low_slope]).all():
        raise ValueError('Invalid rear calf gain')

    def predict(obs):
        # P1 encodes the forward command in float32. Anchor the gain at 0.60 m/s.
        scale = gain
        if slope or low_slope:
            dv = float(obs[0]-np.float32(.60))
            scale += (slope if dv >= 0. else low_slope)*dv
        result = actor(obs).astype(float)
        result[4] *= min(1.25, max(.8, scale))
        return result
    return predict


class TimingDriver(Driver):
    def __init__(self, seed, weights, *, d435=False):
        super().__init__(seed, d435=d435)
        actor = self.lift.actor
        if d435:
            with np.load(weights, allow_pickle=False) as data:
                if 'grade_version' in data:
                    from .terrain_grade import GradeAssist
                    if str(data['grade_version'])!='D1-grade-v1' or 'traction' not in data:
                        raise ValueError('Unsupported slope policy')
                    self.grade = GradeAssist()
                if 'rear_calf_gain' in data:
                    low = data.get('rear_calf_low_slope')
                    actor = scaled_actor(actor, data['rear_calf_gain'].item(),
                                         float(data.get('rear_calf_slope', 0.)),
                                         None if low is None else low.item())
                if 'advance' in data:
                    from .advance_policy import load_advance
                    self.lift = load_advance(data, actor)
                    if 'elevation' in data:
                        from .elevation_policy import ElevationLift, ElevationMap
                        self.uses_grid = True
                        self.map = ElevationMap()
                        self.lift = ElevationLift(self.lift,self.map,data)
                        if 'robust_version' in data:
                            from .robust_policy import configure, VERSION
                            if str(data['robust_version'])!=VERSION:
                                raise ValueError('Unsupported robust policy version')
                            configure(self)
                            if 'transfer' in data:
                                from .transfer_policy import TransferLift
                                if 'confidence' in data:
                                    from .confidence_policy import ConfidenceLift, ConfidenceMap
                                    if 'curriculum' in data:
                                        from .curriculum_policy import CorridorMap
                                        self.map = self.lift.terrain = CorridorMap()
                                    else:
                                        self.map = self.lift.terrain = ConfidenceMap()
                                    self.lift = ConfidenceLift(self.lift,data)
                                else:
                                    self.lift = TransferLift(self.lift,data)
                    return
                if 'smooth' in data:
                    from .smooth_policy import load_smooth
                    self.lift = load_smooth(data, actor)
                    return
                if 'drive' in data:
                    from .split_policy import load_split
                    self.lift = load_split(data, actor)
                    return
                if 'pace' in data:
                    from .pace_policy import load_pace
                    self.lift = load_pace(data, actor)
                    return
                if 'residual' in data:
                    from .clear_policy import load_joint
                    self.lift = load_joint(data, actor)
                    return
        self.lift = TimedLift(actor, TimingPolicy(weights))

    def step(self, tick, body, speed, gravity, depth, base):
        if hasattr(self.lift, 'inertial'):
            self.lift.inertial = speed
        wheel, action, edges = super().step(tick, body, speed, gravity, depth, base)
        if hasattr(self,'grade') and self.mode=='auto':
            wheel,action = self.grade.apply(body,speed,self.map,wheel,action,edges)
        return wheel,action,edges
