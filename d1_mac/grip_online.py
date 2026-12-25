"""Continuous, load-qualified slip tracking for tall stair residuals."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .grip_policy import FIELDS, LIMIT, Grip


ROOT = Path(__file__).parent/'results/grip_online'


@lru_cache(None)
def load():
    data = json.loads((ROOT/'policy.json').read_text())
    w = np.array(data['control'],float)
    if list(FIELDS)!=data['fields'] or w.shape!=LIMIT.shape or not (abs(w)<=LIMIT).all():
        raise ValueError('Invalid online stair residual')
    return tuple(w.tolist())


def clip(x):
    return min(1.,max(0.,x))


class Slip:
    """Infer risk, not a calibrated coefficient. No simulator references."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.risk = self.confidence = self.filtered = 0.

    def sense(self,axle,force,velocity,excursion):
        # Require both wheels of the sampled axle to carry load. Reject impacts,
        # transient spin and most vertical-face contact during a leg swing.
        peak = confidence = 0.
        for i,v in enumerate(axle):
            a,b = force[2*i:2*i+2]
            c = clip((min(a,b)-18.)/25.)*clip((350.-max(a,b))/90.)
            confidence = max(confidence,c)
            peak = max(peak,c*clip((v-velocity-.005-.13*excursion)/(.025+.24*excursion)))
        self.confidence = confidence
        self.filtered = .62*self.filtered+.38*peak
        self.risk = max(self.risk*(.997 if confidence>0 else .995),self.filtered)
        return self.risk


class Online(Grip,Slip):
    def __init__(self,w=None,*,guard=True):
        Grip.__init__(self,load() if w is None else w)
        self.guard = guard
        self.reset()

    def step(self,body,speed,edges,delta,axle,force):
        if body[0]<=0:
            self.reset()
            return delta
        # The native gait extends the supporting leg rapidly. Ignore brief
        # recontacts during extension for *initial* activation. Continue
        # tracking a previously observed slide throughout the transfer.
        if self.guard and self.risk<=.18 and max(delta[1],delta[4])>.20:
            force = (0.,)*4
        excursion = clip(max(abs(delta[1]),abs(delta[4]))*5.+abs(body[3])*.35)
        risk = self.sense(axle,force,speed,excursion)
        gain = clip((risk-.18)*5.)
        if not gain:
            return delta
        # Reuse the bounded ten-parameter residual only, not its launch gate.
        adjusted = self.residual(body,speed,edges,delta)
        if adjusted is delta or gain==1.:
            return adjusted
        return delta+gain*(adjusted-delta)
