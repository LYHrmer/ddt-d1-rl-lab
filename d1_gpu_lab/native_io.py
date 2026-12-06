"""NumPy deployment encoder for native CPU MuJoCo and ONNX Runtime."""
import math

import numpy as np

from .contract_spec import ACTION_DIM, ACTION_SCALE, DEFAULT_Q, FRAME_SIZE, HISTORY, KD, KP, POLICY_DT, SCHEMA, TORQUE_LIMIT
from .map_geometry import (DELAY_TICKS, DEPTH_DIRECTIONS, DEPTH_ORIGIN, GRID_XY, HEIGHT_SCALE, MIN_SUPPORT,
                           MOTION_VARIANCE, NOMINAL_HEIGHT, NX, NY, RAY_MAX, RAY_MIN, RESOLUTION, SAMPLE_TICKS,
                           SIGMA_PROCESS, VAR_MAX, VAR_MEAS, VAR_MIN, WHEEL_RADIUS, X_MIN, Y_MIN)


class NativeElevationMap:
    """Single-robot evaluation of the same causal map with degradation disabled."""

    def __init__(self):
        self.grid = np.asarray(GRID_XY, dtype=np.float32).reshape(NX, NY, 2)
        self.mount = np.asarray(DEPTH_ORIGIN, dtype=np.float32)
        self.rays = np.asarray(DEPTH_DIRECTIONS, dtype=np.float32)
        self.height = np.zeros((NX, NY), dtype=np.float32)
        self.variance = np.full_like(self.height, VAR_MAX)
        self.support = np.zeros_like(self.height)
        self.pending = [None]*DELAY_TICKS
        self.tick = 0

    @property
    def sample_due(self):
        return self.tick % SAMPLE_TICKS == 0

    def _warp(self, dx, dyaw, cosine, sine):
        x, y = np.moveaxis(self.grid, -1, 0)
        prev_x = (cosine*x - sine*y + dx - .30)/.70
        prev_y = (sine*x + cosine*y)/.30
        ix, iy = (prev_x+1.)*((NX-1)/2), (prev_y+1.)*((NY-1)/2)
        i0, j0 = np.floor(ix).astype(int), np.floor(iy).astype(int)
        tx, ty = ix-i0, iy-j0
        s, h, v = self.support, self.height, self.variance
        moments = np.stack((s, s*h, s*(v+h*h)), axis=-1)
        samples = np.zeros_like(moments)
        for di, wx in ((0, 1.-tx), (1, tx)):
            for dj, wy in ((0, 1.-ty), (1, ty)):
                i, j = i0+di, j0+dj
                valid = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
                weight = np.asarray(wx*wy*valid, dtype=np.float32)
                samples += weight[..., None]*moments[i.clip(0, NX-1), j.clip(0, NY-1)]
        weight, height, second = np.moveaxis(samples, -1, 0)
        inside = (abs(prev_x) <= 1.+1e-6) & (abs(prev_y) <= 1.+1e-6) & (weight > 1e-6)
        denom = np.maximum(weight, 1e-6)
        height = height/denom
        var = np.clip(second/denom - height*height, VAR_MIN, VAR_MAX)
        growth = SIGMA_PROCESS**2*POLICY_DT + MOTION_VARIANCE*(abs(dx)+abs(dyaw))
        self.support = np.where(inside, weight, 0.)
        self.height = np.where(inside, height, 0.)
        self.variance = np.where(inside, np.minimum(var+growth, VAR_MAX), VAR_MAX)

    def _fuse(self, points):
        ix = np.rint((points[:, 0]-X_MIN)/RESOLUTION).astype(int)
        iy = np.rint((points[:, 1]-Y_MIN)/RESOLUTION).astype(int)
        inside = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
        cell = (ix*NY+iy)[inside]
        heights = points[inside, 2]
        for flat in np.unique(cell):
            i, j = divmod(int(flat), NY)
            returns = np.sort(heights[cell == flat])
            measured = returns[-2] if len(returns) >= 3 else returns[-1]
            h, v = self.height[i, j], self.variance[i, j]
            total = v+VAR_MEAS
            if self.support[i, j] < MIN_SUPPORT or abs(measured-h) > 3.*math.sqrt(total):
                self.height[i, j], self.variance[i, j] = measured, VAR_MEAS
            else:
                gain = v/total
                self.height[i, j] = h+gain*(measured-h)
                self.variance[i, j] = max(gain*VAR_MEAS, VAR_MIN)
            self.support[i, j] = 1.

    def update(self, wheel_dq, gyro_body, gravity_body, ranges=None):
        wheels, gyro, g = (np.asarray(v, dtype=np.float32) for v in (wheel_dq, gyro_body, gravity_body))
        dx = np.sort(wheels)[1:3].mean()*(WHEEL_RADIUS*POLICY_DT)
        dyaw = -(g[1]*gyro[1]+g[2]*gyro[2])/max(g[1]**2+g[2]**2, .25)*POLICY_DT
        cosine, sine = np.float32(math.cos(dyaw)), np.float32(math.sin(dyaw))
        self._warp(dx, dyaw, cosine, sine)
        for packet in self.pending:
            if packet is not None:
                x, y = packet[:, 0]-dx, packet[:, 1].copy()
                packet[:, 0] = cosine*x+sine*y
                packet[:, 1] = -sine*x+cosine*y
        packet = self.pending.pop(0)
        if packet is not None:
            self._fuse(packet)
        captured = None
        if ranges is not None and self.sample_due:
            ranges = np.asarray(ranges, dtype=np.float32)
            valid = (ranges >= RAY_MIN) & (ranges < RAY_MAX)
            if valid.any():
                up = -g/max(np.linalg.norm(g), 1e-12)
                forward = np.asarray((1., 0., 0.), dtype=np.float32)-up[0]*up
                forward /= max(np.linalg.norm(forward), 1e-12)
                basis = np.stack((forward, np.cross(up, forward), up), axis=-1)
                captured = (self.mount+ranges[valid, None]*self.rays[valid]) @ basis
                captured[:, 2] += NOMINAL_HEIGHT
        self.pending.append(captured)
        self.tick += 1
        seen = self.support >= MIN_SUPPORT
        height = np.where(seen, np.clip(self.height/HEIGHT_SCALE, -1., 1.), 0.)
        uncertainty = np.where(seen, np.clip(np.log(self.variance/VAR_MIN)/math.log(VAR_MAX/VAR_MIN), 0., 1.), 1.)
        return np.stack((height, uncertainty, seen.astype(np.float32)))


class NativeDeployIO:
    """Actor inputs and the deployed one-tick action FIFO at the 50 Hz boundary."""

    def __init__(self):
        self.filtered = np.zeros(3, dtype=np.float32)
        self.history = np.zeros((HISTORY, FRAME_SIZE), dtype=np.float32)
        self.first = True
        self.last_clipped = np.zeros(ACTION_DIM, dtype=np.float32)

    def observe(self, gyro, gravity, command, joint_q, joint_dq, elevation=None):
        gyro, gravity, command, q, dq = (np.asarray(v, dtype=np.float32)
                                         for v in (gyro, gravity, command, joint_q, joint_dq))
        self.filtered = .97*gyro + .03*self.filtered
        bounded = np.clip(command, np.asarray(SCHEMA["command_min"], dtype=np.float32),
                          np.asarray(SCHEMA["command_max"], dtype=np.float32))
        offset = q-np.asarray(DEFAULT_Q, dtype=np.float32)
        offset[3::4] = 0.
        frame = np.concatenate((.25*self.filtered, gravity, bounded*np.asarray(SCHEMA["command_scale"], np.float32),
                                offset, .05*dq, self.last_clipped))
        if self.first:
            self.history[:] = frame
            self.first = False
        bases = (frame, self.history.ravel())
        row = np.concatenate(bases if elevation is None else (*bases, elevation.ravel()))
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame
        return row[None].astype(np.float32, copy=False)

    def issue(self, action):
        delayed = self.last_clipped
        self.last_clipped = np.clip(action, -1., 1.)
        return delayed


def native_torque(action, q, dq, *, action_scale=ACTION_SCALE):
    scaled = np.asarray(action, dtype=np.float64)*action_scale
    target_q = np.asarray(DEFAULT_Q)+scaled
    target_dq = np.zeros(ACTION_DIM)
    target_dq[3::4] = scaled[3::4]
    limits = np.asarray(TORQUE_LIMIT)
    return np.clip(np.asarray(KP)*(target_q-q) + np.asarray(KD)*(target_dq-dq), -limits, limits)
