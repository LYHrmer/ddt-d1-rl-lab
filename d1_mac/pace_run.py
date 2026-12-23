"""Same D435, plant and command schedule for training checks and paired replay."""
from pathlib import Path

from .mixed import episode, START, DT
from .pace_metrics import PaceAudit
from .random_select import scene
from .timing import TimingDriver
from .timing_eval import Recorder

BASE = Path(__file__).parent/'results/clearance/joint.npz'


def run_episode(weights, seed, speed, x, record=False, *, audit_type=PaceAudit):
    driver = Recorder(TimingDriver(seed, weights, d435=True), 'auto')
    row, steps, frames = episode(scene(0.), driver, speed, START+round(5./speed/DT), x,
                                 trace=record, audit_type=audit_type)
    driver.annotate(row, steps)
    return row, steps, frames
