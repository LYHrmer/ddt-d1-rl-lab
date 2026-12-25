"""P0 virtual dynamometer. See P0_MOTOR.md for assumptions and units."""
from copy import copy
import math

import mujoco as mj
import numpy as np

from .energy_meter import DEFAULTS, DT, EnergyMeter

WINDOW = 50   # 100 ms at 500 Hz


def _number(settings, name, default, low=0., high=math.inf, positive=False):
    n = float(settings.get(name, default))
    if not math.isfinite(n) or not low <= n <= high or (positive and n <= 0):
        raise ValueError(f'Invalid {name}: {n}')
    return n


def apply_domain(p, domain):
    """Apply mechanical variation once after the common warm-up. Do not mutate the cached scene."""
    mass = _number(domain, 'mass', 1., positive=True)
    inertia = _number(domain, 'inertia', mass, positive=True)
    damping = _number(domain, 'damping', 1.)
    mu = None if domain.get('mu') is None else _number(domain, 'mu', 1., positive=True)
    if mass == inertia == damping == 1. and mu is None:
        return
    m = copy(p.m)  # MuJoCo's copy allocates independent backing storage.
    robot = m.body_rootid == p.b
    m.body_mass[robot] *= mass
    m.body_inertia[robot] *= inertia
    m.dof_damping[6:22] *= damping
    if mu is not None:
        # MuJoCo combines friction at both ends of a contact.
        m.geom_friction[m.geom_bodyid == 0, 0] = mu
        m.geom_friction[p.w, 0] = mu
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m, spec))
    mj.mj_getState(p.m, p.d, state, spec)
    mj.mj_setState(m, d, state, spec)
    mj.mj_forward(m, d)
    p.m, p.d = m, d


def motor_parameters(k):
    """Map relative Kt and winding resistance to loss coefficients on each output shaft."""
    names = {'kt', 'resistance', 'speed', 'idle', 'regen', 'soc', 'batteryR'}
    axes = []
    for group in ('leg', 'wheel'):
        def scale(field, *, positive=False):
            key = group+field[0].upper()+field[1:]
            names.add(key)
            return _number(k, key, _number(k, field, 1., positive=positive), positive=positive)
        coeff = [DEFAULTS[group+'Copper']*scale('resistance')/scale('kt', positive=True)**2,
                 DEFAULTS[group+'Speed']*scale('speed'), DEFAULTS[group+'Idle']*scale('idle')]
        axes.extend([coeff]*(3 if group == 'leg' else 1))
    if set(k)-names:
        raise ValueError('Unknown motor parameters: '+str(sorted(set(k)-names)))
    return (np.tile(axes,(4,1)).T, _number(k, 'regen', 0., high=1.),
            44.+8.*_number(k,'soc',.5,high=1.), _number(k,'batteryR',.04))


def _empty():
    return dict(batteryJ=0., busJ=0., peakW=0., peak100W=0., overloadJ=0., busPeakW=0.)


def _integrate(stats, previous, features, params):
    shaft, tau2, omega2 = features
    (copper, speed, idle), regen, voltage, resistance = params
    power = shaft + tau2*copper + omega2*speed + idle
    bus = (np.maximum(power,0.) + regen*np.minimum(power,0.)).sum(axis=1)
    # Stable low-current root of P=(Voc-I*R)I, including negative (charging) power.
    disc = voltage**2 - 4.*resistance*bus
    current = 2.*bus/(voltage + np.sqrt(np.maximum(0.,disc)))
    if resistance and disc.min()<0.:
        current = np.minimum(current,voltage/(2.*resistance))
        stats['overloadJ'] += float(np.maximum(0.,bus-voltage**2/(4.*resistance)).sum())*DT
    battery = bus + resistance*current**2
    stats['batteryJ'] += float(battery.sum())*DT
    stats['busJ'] += float(bus.sum())*DT
    stats['peakW'] = max(stats['peakW'],float(battery.max()))
    stats['busPeakW'] = max(stats['busPeakW'],float(bus.max()))
    wave = np.concatenate((previous,battery))
    sums = np.cumsum(np.r_[0.,wave])
    stats['peak100W'] = max(stats['peak100W'],float((sums[WINDOW:]-sums[:-WINDOW]).max())/WINDOW)
    return wave[1-WINDOW:].copy()


class P0Meter(EnergyMeter):
    """Keep the legacy mechanical and electrical fields, add an independent pack estimate."""
    def __init__(self,p,domain):
        super().__init__(p)
        if abs(p.m.opt.timestep-DT)>1e-12:
            raise ValueError('Expected 500 Hz MuJoCo integration')
        self.motors = [motor_parameters(k) for k in domain.get('motors',[{}])]
        if not self.motors:
            raise ValueError('At least one motor profile is required')
        self._samples = np.empty((24576,2,16))
        self._index = 0
        self._tail = np.zeros(WINDOW-1)
        self._stats = _empty()
        self._nominal_peak = 0.

    def record(self,p):
        if self.ticks == len(self._samples):
            self._samples.resize((2*self.ticks,2,16),refcheck=False)
        self._samples[self.ticks,0] = p.d.qfrc_actuator[6:22]
        self._samples[self.ticks,1] = p.d.actuator_velocity
        super().record(p)

    def _features(self, start):
        tau = self._samples[start:self.ticks,0]
        omega = self._samples[start:self.ticks,1]
        return tau*omega, tau*tau, omega*omega

    def _flush(self):
        if self._index < self.ticks:
            f = self._features(self._index)
            self._tail = _integrate(self._stats,self._tail,f,self.motors[0])
            nominal = f[0] + f[1]*self.copper + f[2]*self.speed + self.idle
            self._nominal_peak = max(self._nominal_peak,float(np.maximum(nominal,0.).sum(1).max()))
            self._index = self.ticks

    def snapshot(self):
        self._flush()
        return dict(super().snapshot(), **self._stats, nominalPeakW=self._nominal_peak)

    def evaluate(self):
        """Evaluate all profiles on exactly the same recorded torque and speed history."""
        self._flush()
        results = [self._stats.copy()]
        if len(self.motors)>1:
            f = self._features(0)
            for model in self.motors[1:]:
                stats = _empty()
                if self.ticks:
                    _integrate(stats,np.zeros(WINDOW-1),f,model)
                results.append(stats)
        return results


class LiveMeter(EnergyMeter):
    """Nominal P0 display meter for sessions of unbounded duration.

    Flush a fixed-size staging buffer when full or on demand. Across flushes
    only cumulative statistics and the last 49 power samples are needed.
    """
    def __init__(self,p):
        super().__init__(p)
        if abs(p.m.opt.timestep-DT)>1e-12:
            raise ValueError('Expected 500 Hz MuJoCo integration')
        self._params = motor_parameters({})
        self._pending = np.empty((128,2,16))
        self._used = 0
        self._tail = np.zeros(WINDOW-1)
        self._stats = _empty()

    def record(self,p):
        self._pending[self._used,0] = p.d.qfrc_actuator[6:22]
        self._pending[self._used,1] = p.d.actuator_velocity
        self._used += 1
        super().record(p)
        if self._used == len(self._pending):
            self._flush()

    def _flush(self):
        if self._used:
            tau = self._pending[:self._used,0]
            omega = self._pending[:self._used,1]
            features = tau*omega, tau*tau, omega*omega
            self._tail = _integrate(self._stats,self._tail,features,self._params)
            self._used = 0

    def snapshot(self):
        self._flush()
        return dict(super().snapshot(), **self._stats, nominalPeakW=self._stats['busPeakW'])
