"""Uncalibrated joint-side power estimate for D1 link courses.

At each 2 ms step for each of the 16 driven joints, in SI units:
    P = torque * angular_rate + copper * torque² + speed * angular_rate² + idle
    electricJ = integral of max(P,0) - regen * max(-P,0)
Coefficients (W/(N m)^2, W/(rad/s)^2, W per energized axis) are illustrative
and include neither battery losses nor auxiliary loads. No default recovery.
PositiveJ/NegativeJ denote mechanical output and absorbed work magnitudes.
PositiveElectricJ/NegativeElectricJ are the corresponding electrical integrals.
The torque² and speed² integrals can rescale signed net energy, but changing
loss coefficients requires a replay to recover the clipped draw or return.

slipM integrates tangential speed averaged over four wheels (airborne wheels
contribute zero, simultaneous contacts weighted by normal force). slipJ is
absolute tangential contact work, never an additional electrical charge.
"""
import math
import numpy as np
import mujoco as mj

DEFAULTS = dict(wheelCopper=.25,wheelSpeed=.004,wheelIdle=.20,
                legCopper=.012,legSpeed=.02,legIdle=.12,regen=0.)
DT = .002


def parameters(coefficients):
    k = {**DEFAULTS,**(coefficients or {})}
    if set(k)!=set(DEFAULTS) or any(not math.isfinite(x) or x<0 for x in k.values()) or k['regen']>1:
        raise ValueError('Invalid motor loss coefficients')
    return k


def signed_net_j(stats,coefficients=None):
    """Signed net energy, before braking clipping or recovery efficiency."""
    k = parameters(coefficients)
    return sum(stats[g+'PositiveJ']-stats[g+'NegativeJ']+k[g+'Copper']*stats[g+'Torque2']
               +k[g+'Speed']*stats[g+'Speed2']+n*k[g+'Idle']*stats['elapsedS']
               for g,n in (('wheel',4),('leg',12)))


class EnergyMeter:
    def __init__(self,p,coefficients=None):
        if p.m.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC or p.m.nu!=16:
            raise ValueError('Expected D1 elliptic contact model')
        # Unit gearing maps each motor to exactly one joint. actuator_velocity
        # is synchronous with force, unlike qvel after an integration step.
        if (not np.all(p.m.actuator_gear[:,0]==1.) or
                not np.array_equal(p.m.jnt_dofadr[p.m.actuator_trnid[:,0]],np.arange(6,22))):
            raise ValueError('Expected direct D1 motor transmissions')
        k = self.coefficients = parameters(coefficients)
        self.copper,self.speed,self.idle = (np.tile([k['leg'+key]]*3+[k['wheel'+key]],4)
                                         for key in ('Copper','Speed','Idle'))
        self.wheels = set(p.w)
        self.totals = np.zeros((6,16))
        self.slip_m = self.slip_j = 0.
        self.ticks = 0

    def record(self,p):
        d = p.d
        torque,speed = d.qfrc_actuator[6:22],d.actuator_velocity
        power = torque*speed
        self.totals[0] += np.maximum(power,0.)
        self.totals[1] += np.maximum(-power,0.)
        torque2,speed2 = torque*torque,speed*speed
        self.totals[2] += torque2
        self.totals[3] += speed2
        electric = power+self.copper*torque2+self.speed*speed2+self.idle
        self.totals[4] += np.maximum(electric,0.)
        self.totals[5] += np.maximum(-electric,0.)
        self.ticks += 1
        if not d.ncon:
            return
        # For elliptic cones the two rows after the normal are the contact
        # Jacobian times generalized velocity and its conjugate force. Both
        # refer to the same instant, before the integrator advances qvel.
        force,vel = d.efc_force,d.efc_vel
        contacts = {}
        for c in d.contact:
            a,b = c.geom1,c.geom2
            if b in self.wheels:
                a,b = b,a
            i = c.efc_address
            if a not in self.wheels or p.m.geom_bodyid[b]!=0 or c.dim<3 or i<0 or force[i]<=0:
                continue
            v,w = vel[i+1],vel[i+2]
            f,total = contacts.get(a,(0.,0.))
            contacts[a] = (f+force[i],total+force[i]*math.hypot(v,w))
            self.slip_j += abs(force[i+1]*v+force[i+2]*w)*DT
        self.slip_m += sum(total/f for f,total in contacts.values())*DT/4

    def snapshot(self):
        stats = dict(elapsedS=self.ticks*DT,slipM=float(self.slip_m),slipJ=float(self.slip_j))
        names = ('PositiveJ','NegativeJ','Torque2','Speed2','PositiveElectricJ','NegativeElectricJ')
        for name,row in zip(names,self.totals):
            stats['wheel'+name] = float(row[3::4].sum()*DT)
            stats['leg'+name] = float(row.reshape(4,4)[:,:3].sum()*DT)
            if name.endswith('J'):
                stats[name[0].lower()+name[1:]] = stats['wheel'+name]+stats['leg'+name]
        k = self.coefficients
        for g in ('wheel','leg'):
            stats[g+'J'] = stats[g+'PositiveElectricJ']-k['regen']*stats[g+'NegativeElectricJ']
        stats['copperJ'] = k['wheelCopper']*stats['wheelTorque2']+k['legCopper']*stats['legTorque2']
        stats['speedLossJ'] = k['wheelSpeed']*stats['wheelSpeed2']+k['legSpeed']*stats['legSpeed2']
        stats['idleJ'] = (4*k['wheelIdle']+12*k['legIdle'])*stats['elapsedS']
        stats['electricJ'] = stats['wheelJ']+stats['legJ']
        return stats
