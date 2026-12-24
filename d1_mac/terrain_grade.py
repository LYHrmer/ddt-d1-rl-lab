"""Short uphill assist from rolling D435 lane heights, attitude and velocity.

No course labels, absolute distance, contact signals or simulator profile.
This changes ordinary controller targets upstream of the original FIFO and
servo limits. It cannot increase sustained traction on a long steep grade.
"""
import numpy as np

from .elevation import DX, X


def sustained_rise(terrain):
    """Look for a coherent positive incline in at least two of three lanes."""
    if terrain.field is None or terrain.scan_tick < 0 or terrain.last_tick-terrain.scan_tick > 15:
        return False
    origin,h,quality = terrain.field
    x = X + origin-terrain.travel
    # Differences across two cells reject isolated jumps. A step can affect
    # two rows; require at least ten supporting rows in a 30 cm interval.
    valid = (quality[2:]>.30)&(quality[:-2]>.30)
    slope = (h[2:]-h[:-2])/(2*DX)
    agreed = (valid & (slope>.31) & (slope<.56)).sum(axis=1)>=2
    agreed &= (x[1:-1]>-.40)&(x[1:-1]<1.2)
    if agreed.sum()<10:
        return False
    return bool(np.convolve(agreed,np.ones(12,dtype=int),'valid').max()>=10)


class GradeAssist:
    """Extend wheelbase and pre-load the legs before a sustained rise."""
    def __init__(self):
        self.mix = self.extend = 0.
        self.scan = -1
        self.up = False
        self.ticks = 0

    def apply(self,body,speed,terrain,wheel,action,edges):
        cmd = float(body[0])
        if cmd<=0. or any(-.38<d<.72 for d,_ in edges):
            self.mix = self.extend = 0.
            return wheel,action
        if self.scan!=terrain.scan_tick:
            self.scan = terrain.scan_tick
            self.up = sustained_rise(terrain)
        active = self.up and terrain.last_tick-self.scan<=15
        self.mix += max(-.08,min(.08,float(active)-self.mix))
        if self.mix<=0.:
            self.extend = 0.
            return wheel,action
        self.ticks += 1
        # body[3] is pitch in radians times ten, nose-up negative.
        tilt = max(0.,min(1.,-float(body[3])/3.5))
        load = max(0.,min(1.,(tilt-.32)*2.))
        demand = max(0.,min(1.,(cmd+.50-speed)*3.))
        self.extend += max(-.03,min(.03,load*demand-self.extend))
        # Transfer support as the measured pitch rises and propulsion lags.
        reach = self.extend
        stance = np.array([-.25,-.31*reach,0.,.25,.40*reach,0.])
        approach = min(.81,cmd+.025)
        force = max(0.,min(1.,(tilt-.02)*6.))
        drive = approach+(1.-approach)*force
        return (wheel+self.mix*(drive-wheel),action+self.mix*(stance-action))
