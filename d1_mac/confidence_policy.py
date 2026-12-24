"""Learned corrections from real-time edge track scatter and inertial speed error."""
from pathlib import Path
import numpy as np

from .robust_policy import RobustMap
from .transfer_policy import TransferLift

BASELINE = Path(__file__).parent/'results/transfer/fit/final.npz'
VERSION = 'D1-confidence-v1'
SENSORS = ('short_before','short_after','uneven_rise','position_drift',
           'height_drift','uncertain_short','velocity_error','pitch')
PLAN = 4*len(SENSORS)
SIZE = PLAN+3*3


def validate(w):
    if w.shape != (SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid confidence policy parameters')


def save(path,w,*,continuation=None):
    validate(w)
    with np.load(BASELINE,allow_pickle=False) as f:
        metadata = {} if continuation is None else dict(continuation=float(continuation))
        np.savez(path,**dict(f),confidence=w,confidence_version=VERSION,**metadata)


class ConfidenceMap(RobustMap):
    """Remember recent fused measurements in odometry coordinates, before the blind zone."""
    def clear(self):
        super().clear()
        self.history = {}

    def _fuse(self,at,travel,cloud):
        super()._fuse(at,travel,cloud)
        history = {}
        for track in self.tracks:
            pos,h,t,n = track
            # Hold the track object as well as its id until the next fusion.
            _,samples = self.history.get(id(track),(track,[]))
            if at==t:
                samples = samples[-7:]+[(pos,h,t)]
            history[id(track)] = (track,samples)
        self.history = history

    def uncertainty(self,d):
        """Bounded dispersion index, never an assumed probability of failure."""
        for track in self.tracks:
            pos,h,t,n = track
            if n<2 or abs(pos-self.travel-d)>1.e-6:
                continue
            _,samples = self.history.get(id(track),(track,[]))
            if len(samples)<2:
                break
            xy = np.array(samples)[:,:2]
            scale = np.array([.006,.002])
            drift = np.clip((xy[-1]-np.median(xy,axis=0))/scale,-1.5,1.5)
            spread = np.max(np.ptp(xy,axis=0)/scale)
            age = max(0.,(self.last_tick-t-10)/15.)
            sparse = 1.-min(1.,len(samples)/6.)
            return float(min(1.,max(spread,age,sparse))),*map(float,drift)
        return 1.,0.,0.


def inputs(obs,quality,velocity):
    u,dx,dh = quality
    # Reject missing neighbours (.60 m sentinel), preserve continuous timing at .30 m.
    short = np.clip(((obs[2:4]-1.)*.30-.002)/.011,0.,1.)
    rise = np.clip((obs[1]-1.)/.8,-1.,1.)
    level = max(*short,abs(dx),abs(dh))
    return np.array([*short,level*rise,dx,dh,u*short[0],
                     level*np.clip((velocity-(.625+obs[0]/5.))*5.,-1.,1.),level*obs[5]])


class ConfidenceLift(TransferLift):
    def __init__(self,prior,data):
        if str(data['confidence_version'])!=VERSION:
            raise ValueError('Unsupported confidence policy')
        super().__init__(prior,data)
        self.set_confidence(data['confidence'])
        prior.prior.base.prior.refine = self.refine
        self.continuation = float(data.get('continuation',0.))
        if not 0.<=self.continuation<=1.:
            raise ValueError('Invalid continuation damping')
        self.integral = 0.
        self.defer_speed = False
        self.pending_speed = None
        self.decisions = []
        self.handover = None
        if 'eight' in data:
            from .eight_policy import AxleTransfer
            self.handover = AxleTransfer(data)
        elif 'traction' in data:
            from .terrain_policy import Traction
            self.handover = Traction(data)
        elif 'balance' in data:
            from .curriculum_balance import Balance
            self.handover = Balance(data['curriculum'],str(data['curriculum_version']),
                                    data['balance'],str(data['balance_version']),embedded=data['continuous'])
        elif 'curriculum' in data:
            from .curriculum_policy import GridControl
            self.handover = GridControl(data['curriculum'],str(data['curriculum_version']),
                                        embedded=data['continuous'])
        elif 'continuous' in data:
            from .continuous_policy import Continuous
            self.handover = Continuous(data['continuous'],str(data['continuous_version']))
        elif 'handover' in data:
            from .hard_policy import Handover
            self.handover = Handover(data['handover'],str(data['handover_version']))

    def set_confidence(self,w):
        validate(w)
        self.plan_weights = w[:PLAN].reshape(4,-1)
        self.velocity = w[PLAN:].reshape(3,3)

    def refine(self,d,obs,trigger,gain):
        quality = self.terrain.uncertainty(d)
        x = inputs(obs,quality,self.inertial)
        v = .625+obs[0]/5.
        # Retain the calibrated high-speed swing. Wheel control remains adaptive.
        factor = min(1.,max(0.,(.75-v)/.065))
        delta = factor*np.tanh(self.plan_weights @ x)
        # Dampen changes on closely spaced edges when a successor is already
        # confirmed. The following gap's zero sentinel means no confirmed edge.
        if obs[3]>0.:
            compression = min(1.,max(0.,(obs[2]-1.)*.30/.008))
            delta *= 1.-self.continuation*compression
        new = np.clip(trigger+.021*delta[:2],.08,.24)
        adjusted = gain*(1.+.075*delta[2:])
        if self.handover is not None:
            new,adjusted = self.handover.plan(self.terrain,self.visible,d,obs,new,adjusted)
            delta[2:] = (adjusted/gain-1.)/.075
        if hasattr(self,'fusion_lead'):
            # Only applied to an optically confirmed edge in the fusion pilot.
            new = np.clip(new+self.fusion_lead,.070,.300)
            if getattr(self,'recovery',None) is not None:
                new,adjusted = self.recovery.plan(self.terrain,self.visible,d,new,adjusted)
        self.decisions.append((self.terrain.last_tick,*quality,*(new-trigger),*delta[2:]))
        return new,adjusted

    def step(self,body,wheel,edges):
        if self.handover is not None:
            if hasattr(self.handover,'sense'):
                self.handover.sense(body)
            self.visible = edges
            if hasattr(self.handover,'project'):
                edges = self.handover.project(edges,self.inertial)
        action = super().step(body,wheel,edges)
        cmd = float(body[0])
        if cmd<=0. or not edges:
            self.integral = 0.
            if cmd>0. and getattr(self.handover,'road_enabled',False):
                self.handover.drive(self.terrain,cmd,self.inertial,action)
            return action
        if edges[0][0]<.32:
            self.integral = min(.08,max(-.08,self.integral+.02*(cmd-self.inertial)))
        # Apply the accumulated error on departure from the last confirmed edge.
        far = edges[-1][0]
        gate = max(0.,min(1.,(.21-far)/.12,(far+.28)/.09))
        if gate:
            if self.defer_speed:
                self.pending_speed = cmd,gate
            else:
                self.apply_speed(action,cmd,gate)
        if self.handover is not None:
            self.handover.drive(self.terrain,cmd,self.inertial,action)
        return action

    def apply_speed(self,action,cmd,gate):
        """Only these nine coefficients may vary after the shared approach."""
        lo = max(0.,min(1.,(.6-cmd)/.055))
        hi = max(0.,min(1.,(cmd-.68)/.07))
        k = np.array([lo,1.-lo-hi,hi]) @ self.velocity
        u = k @ [1.,self.integral*25.,np.clip(4.*(cmd-self.inertial),-1.,1.)]
        action[2::3] = np.clip(action[2::3]+gate*np.clip(u,-1.6,1.6),-5.,5.)
