"""PPO timing adapter. Camera, physical simulation and the other actors stay fixed."""
from .mixed import Driver
from task_a.tools.d1g2_taska_timing import TimedLift, TimingPolicy


class TimingDriver(Driver):
    def __init__(self, seed, weights):
        super().__init__(seed)
        self.lift = TimedLift(self.lift.actor, TimingPolicy(weights))
