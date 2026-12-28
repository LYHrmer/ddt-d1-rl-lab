"""Synthetic motor bus and inertial packets. Contact labels live outside this module."""
from typing import NamedTuple
import numpy as np

# Virtual, joint-side torque per ampere. No measured D1 electrical calibration.
KT=np.tile([.75,.95,.95,.22],4)
DT=.002


class Packet(NamedTuple):
    amp: np.ndarray
    angle: np.ndarray
    rate: np.ndarray
    imu: np.ndarray
    prev_rate: np.ndarray
    prev_imu: np.ndarray


def inertial(p):
    return np.concatenate((p.d.sensordata[:3],p.d.qvel[3:6],p.d.xmat[p.b,6:9]))


class Bus:
    """Latch joint rates 2 ms before the end of each 20 ms control cycle."""
    def __init__(self):
        self.lag=None
        self.counter=0

    def record(self,p):
        self.counter=(self.counter+1)%10
        if self.counter==9:
            self.lag=(p.d.qvel[6:22].copy(),inertial(p))

    def read(self,p):
        rate=p.d.qvel[6:22].copy()
        imu=inertial(p)
        prev,prior=self.lag if self.lag is not None else (rate,imu)
        # Unit-gear MuJoCo motors. This emulates an ideal current channel.
        return Packet(p.d.actuator_force[:16]/KT,p.d.qpos[7:23].copy(),rate,imu,prev,prior)


def features(packet):
    amp,q,dq,imu,lag,prev=packet
    # Wheel angle wraps and is uninformative. Only shaft speed is used.
    a=q.reshape(4,4)[:,:3].reshape(12)
    return np.concatenate((amp,a,dq,imu,(dq-lag)/DT,prev[:3],(imu[3:6]-prev[3:6])/DT))
