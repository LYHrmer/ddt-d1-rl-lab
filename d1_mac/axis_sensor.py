"""Axis acquisition and strapdown odometry.

Flat, stationary launch is the reset convention. No simulator object is
accepted by the estimator. The bus is sampled at 500 Hz. MuJoCo's Euler
step leaves its sensor readings at the *start* of that 2 ms interval, i.e.
one sample of gyro/encoder delay at the motor-policy boundary. The body IMU
mount is at the origin, in body coordinates. Noise and resolutions below
are engineering assumptions, not measured D1 hardware specifications.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np


JOINTS = tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR')
               for joint in ('hip','thigh','calf','foot'))
FIELDS = (('accelerometer','trunk_accel'), ('gyro','trunk_gyro'))
DT = .002
TICKS = 131072 / (2*math.pi)


def install(doc):
    """Install the same explicit ordered bus in native and web MJCF."""
    bus = doc.find('sensor')
    if bus is None:
        bus = ET.SubElement(doc, 'sensor')
    if len(bus):
        if len(bus) != 1 or bus[0].tag != 'accelerometer' or (
                bus[0].get('site'),bus[0].get('name')) != ('trunk_imu','trunk_accel'):
            raise ValueError('Axis requires only the calibrated IMU and joint channels')
    for kind,name in FIELDS[len(bus):]:
        ET.SubElement(bus,kind,name=name,site='trunk_imu')
    for kind,tag in [('jointpos','enc'), ('jointvel','tach')]:
        for name in JOINTS:
            ET.SubElement(bus,kind,name=tag+'_'+name,joint=name)


def encoders(data):
    """Same quantized feedback for the servos and the estimator."""
    if len(data)!=38:
        raise ValueError('Expected 38 sensor channels')
    q = np.floor(data[6:22]*TICKS+.5)/TICKS
    rate = np.floor(data[22:38]*1000.+.5)*.001
    return q,rate


def sample(data):
    """Make a detached IMU, angular encoder and tachometer sample."""
    q,rate = encoders(data)
    return data[:3].copy(),data[3:6].copy(),q,rate


class Readout:
    """Simulation of IMU quantization and white noise. Used only at capture."""
    def __init__(self,seed):
        self.seed = int(seed)&0xffffffff or 1

    def _noise(self):
        self.seed = (1664525*self.seed+1013904223)&0xffffffff
        return self.seed/2147483648.-1.

    def __call__(self,packet):
        accel,gyro,q,rate = packet
        a = tuple(math.floor((float(v)+.02*self._noise())*1000.+.5)*.001 for v in accel)
        g = tuple(math.floor((float(v)+.0008*self._noise())*10000.+.5)*.0001 for v in gyro)
        return a,g,q,rate


class Estimator:
    """Propagate gyro by the exponential map. Integrate gravity-free XY.

    Explicit packet order, resolution and additive uniform readout noise
    also used by the JS demo. No map matching or collision-conditioned resets.
    """
    def __init__(self,seed=1):
        self.readout = Readout(seed)
        self.rot = np.eye(3).reshape(9)
        self.gyro = np.zeros(3)
        self.velocity = np.zeros(2)
        self.travel = np.zeros(2)
        self.q,self.rate = np.zeros(16),np.zeros(16)
        self.count = 0

    @property
    def speed(self):
        x,y = self.rot[0],self.rot[3]
        return float((self.velocity[0]*x+self.velocity[1]*y)/max(.25,math.hypot(x,y)))

    def push(self,packet):
        """Simulator entry only. Hardware and replay use integrate directly."""
        self.integrate(self.readout(packet))

    def integrate(self,packet):
        """Integrate one calibrated sample, independent of plant and noise model."""
        (ax,ay,az),(x,y,z),self.q,self.rate = packet
        self.gyro[:] = x,y,z
        if self.count:
            x,y,z = x*DT,y*DT,z*DT
            a = math.sqrt(x*x+y*y+z*z)
            if a:
                s = math.sin(a)/a
                c = 2*(math.sin(a*.5)/a)**2
                inc = np.array(((1-c*(y*y+z*z),c*x*y-s*z,c*x*z+s*y),
                                (c*x*y+s*z,1-c*(x*x+z*z),c*y*z-s*x),
                                (c*x*z-s*y,c*y*z+s*x,1-c*(x*x+y*y))))
                self.rot = (self.rot.reshape(3,3)@inc).ravel()
        self.count += 1
        r = self.rot
        self.velocity[0] += DT*(r[0]*ax+r[1]*ay+r[2]*az)
        self.velocity[1] += DT*(r[3]*ax+r[4]*ay+r[5]*az)
        self.travel += self.velocity*DT
