"""Causal elevation mapping from onboard range, wheel encoder and IMU data."""
import math

import torch
from torch.nn import functional as F

from .contract import POLICY_DT


NX, NY, RESOLUTION = 15, 7, .10
X_MIN, X_MAX, Y_MIN, Y_MAX = -.40, 1., -.30, .30
GRID_XY = tuple((round(X_MIN + i*RESOLUTION, 2), round(Y_MIN + j*RESOLUTION, 2))
                for i in range(NX) for j in range(NY))
DEPTH_ORIGIN = (.36, 0., .055)
DEPTH_PITCH_DEG = (15, 24, 34, 45, 57, 70)
DEPTH_YAW_DEG = tuple(range(-40, 41, 8))
DEPTH_DIRECTIONS = tuple((math.cos(p)*math.cos(y), math.cos(p)*math.sin(y), -math.sin(p))
                         for p in map(math.radians, DEPTH_PITCH_DEG)
                         for y in map(math.radians, DEPTH_YAW_DEG))
RAY_MIN, RAY_MAX = .12, 2.50
SAMPLE_TICKS, DELAY_TICKS = 5, 2
WHEEL_RADIUS = .087
NOMINAL_HEIGHT = .452374  # Nominal base_link height above level ground.
VAR_MIN, VAR_MAX = .01**2, .25
VAR_MEAS = .015**2
SIGMA_PROCESS, MOTION_VARIANCE = .02, .001
MIN_SUPPORT = .05


class LocalElevationMap:
    """Elevation in a gravity-aligned heading frame centred on base_link.

    Supply raw onboard observations once per policy tick. A scan stamped on
    tick k is fused at k+2 and the old map moves using interval-end odometry.
    There is no vertical odometer: height is relative to the nominal ground
    under the current base, with process variance accounting for motion.
    """

    def __init__(self, num_envs, *, device="cpu", dtype=torch.float32, sensor_degradation=False, seed=0):
        self.num_envs = num_envs
        self.sensor_degradation = sensor_degradation
        self._rng = torch.Generator(device=device).manual_seed(seed)
        self._grid = torch.tensor(GRID_XY, device=device, dtype=dtype).reshape(1, NX, NY, 2)
        self._mount = self._grid.new_tensor(DEPTH_ORIGIN)
        self._rays = self._grid.new_tensor(DEPTH_DIRECTIONS)
        self._ray_index = torch.arange(len(DEPTH_DIRECTIONS), device=device)
        self.height = self._grid.new_zeros(num_envs, NX, NY)
        self.variance = torch.full_like(self.height, VAR_MAX)
        self._support = torch.zeros_like(self.height)
        self._age = torch.zeros(num_envs, device=device, dtype=torch.long)
        self._pending = self._grid.new_zeros(num_envs, DELAY_TICKS, len(DEPTH_DIRECTIONS), 3)
        self._pending_valid = torch.zeros_like(self._pending[..., 0], dtype=torch.bool)

    @property
    def sample_due(self):
        return self._age.remainder(SAMPLE_TICKS) == 0

    @property
    def observed(self):
        return self._support >= MIN_SUPPORT

    def reset(self, ids):
        self.height[ids] = 0.
        self.variance[ids] = VAR_MAX
        self._support[ids] = 0.
        self._age[ids] = 0
        self._pending[ids] = 0.
        self._pending_valid[ids] = False

    def _warp(self, dx, dyaw, cosine, sine):
        # Sample the old field at R(dyaw) * p_current + [dx, 0]. Continuous
        # support keeps sparse observations moving under sub-cell translations.
        x, y = self._grid.unbind(-1)
        c, s = cosine[:, None, None], sine[:, None, None]
        prev_x, prev_y = c*x - s*y + dx[:, None, None], s*x + c*y
        sample_grid = torch.stack((prev_y/.30, (prev_x-.30)/.70), dim=-1)
        support = self._support
        # Include the between-cell height variance when interpolating a cliff.
        moments = torch.stack((support, support*self.height,
                               support*(self.variance + self.height.square())), dim=1)
        weight, height, second = F.grid_sample(moments, sample_grid, align_corners=True).unbind(1)
        inside = (sample_grid.abs() <= 1. + 1e-6).all(dim=-1)
        weight = torch.where(inside & (weight > 1e-6), weight, 0.)
        denominator = weight.clamp_min(1e-6)
        height = height / denominator
        var = (second / denominator - height.square()).clamp(VAR_MIN, VAR_MAX)
        growth = SIGMA_PROCESS**2 * POLICY_DT + MOTION_VARIANCE * (dx.abs() + dyaw.abs())
        self.height = torch.where(weight > 0., height, 0.)
        self.variance = torch.where(weight > 0., (var + growth[:, None, None]).clamp_max(VAR_MAX), VAR_MAX)
        self._support = weight

    def _degrade(self, ranges, valid):
        def uniform(*shape):
            return torch.rand(shape, device=ranges.device, dtype=ranges.dtype, generator=self._rng)

        batch = self.num_envs
        ranges = ranges + .01*torch.randn(ranges.shape, device=ranges.device,
                                          dtype=ranges.dtype, generator=self._rng)
        valid = valid & (uniform(*ranges.shape) >= .05 + .10*uniform(batch, 1))
        # A contiguous 2-by-3 block models a single transient occluder.
        rows, cols = len(DEPTH_PITCH_DEG), len(DEPTH_YAW_DEG)
        row = self._ray_index // cols - (uniform(batch, 1)*(rows-1)).long()
        col = self._ray_index % cols - (uniform(batch, 1)*(cols-2)).long()
        block = (row >= 0) & (row < 2) & (col >= 0) & (col < 3)
        valid = valid & ~(block & (uniform(batch, 1) < .25))
        ranges = torch.where(uniform(*ranges.shape) < .01, RAY_MIN + (RAY_MAX-RAY_MIN)*uniform(*ranges.shape), ranges)
        return ranges, valid & (ranges >= RAY_MIN) & (ranges < RAY_MAX)

    def _back_project(self, ranges, gravity_body):
        valid = self.sample_due[:, None] & (ranges >= RAY_MIN) & (ranges < RAY_MAX)
        if self.sensor_degradation:
            ranges, valid = self._degrade(ranges, valid)
        points_body = self._mount + torch.where(valid, ranges, 0.)[..., None]*self._rays
        up = F.normalize(-gravity_body, dim=-1)
        # Project the IMU's forward axis onto the horizontal plane. Save the
        # transformed points with the packet, keeping capture-time roll/pitch.
        forward = F.normalize(points_body.new_tensor((1., 0., 0.)) - up[:, :1]*up, dim=-1)
        left = torch.linalg.cross(up, forward, dim=-1)
        points = points_body @ torch.stack((forward, left, up), dim=-1)
        points[..., 2] += NOMINAL_HEIGHT
        return points, valid

    def _fuse(self, points, valid):
        x, y, z = points.unbind(-1)
        ix = ((x-X_MIN) / RESOLUTION).round().long()
        iy = ((y-Y_MIN) / RESOLUTION).round().long()
        valid = valid & (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
        cell = (ix*NY+iy).clamp(0, NX*NY-1)
        count = torch.zeros_like(self.height.flatten(1), dtype=torch.long).scatter_add_(1, cell, valid.long())
        values = torch.where(valid, z, -torch.inf)
        high = torch.full_like(count, -torch.inf, dtype=z.dtype).scatter_reduce_(1, cell, values, "amax")
        # Use the upper return, discarding a single high outlier when three or
        # more returns share the cell. Low returns on a riser do not dominate.
        first = self._ray_index.expand_as(cell)
        is_high = valid & (values == high.gather(1, cell))
        sentinel = len(DEPTH_DIRECTIONS)
        top_ray = torch.full_like(count, sentinel).scatter_reduce_(1, cell, torch.where(is_high, first, sentinel), "amin")
        remaining = torch.where(first == top_ray.gather(1, cell), -torch.inf, values)
        second = torch.full_like(high, -torch.inf).scatter_reduce_(1, cell, remaining, "amax")
        seen = count.reshape_as(self.height) > 0
        measured = torch.where(count >= 3, second, high).reshape_as(self.height)
        measured = torch.where(seen, measured, 0.)
        total_var = self.variance + VAR_MEAS
        replace = ~self.observed | ((measured-self.height).abs() > 3.*total_var.sqrt())
        gain = self.variance / total_var
        height = torch.where(replace, measured, self.height + gain*(measured-self.height))
        variance = torch.where(replace, VAR_MEAS, (gain*VAR_MEAS).clamp_min(VAR_MIN))
        self.height = torch.where(seen, height, self.height)
        self.variance = torch.where(seen, variance, self.variance)
        self._support = torch.where(seen, 1., self._support)

    def update(self, wheel_dq, gyro_body, gravity_body, ranges=None):
        """Advance 20 ms from four wheel speeds, body gyro/gravity and an optional 66-range scan."""
        dx = wheel_dq.sort(dim=-1).values[:, 1:3].mean(dim=-1) * (WHEEL_RADIUS*POLICY_DT)
        gy, gz = gravity_body[:, 1], gravity_body[:, 2]
        dyaw = -(gy*gyro_body[:, 1] + gz*gyro_body[:, 2]) / (gy.square()+gz.square()).clamp_min(.25) * POLICY_DT
        cosine, sine = dyaw.cos(), dyaw.sin()
        self._warp(dx, dyaw, cosine, sine)

        # Bring both pending acquisitions into the current heading frame.
        # After the shift the packet due now is in slot zero, two ticks old.
        x = self._pending[..., 0] - dx[:, None, None]
        y = self._pending[..., 1].clone()
        c, s = cosine[:, None, None], sine[:, None, None]
        self._pending[..., 0] = c*x + s*y
        self._pending[..., 1] = -s*x + c*y
        self._fuse(self._pending[:, 0], self._pending_valid[:, 0])
        self._pending[:, 0] = self._pending[:, 1]
        self._pending_valid[:, 0] = self._pending_valid[:, 1]
        if ranges is None:
            self._pending[:, 1] = 0.
            self._pending_valid[:, 1] = False
        else:
            self._pending[:, 1], self._pending_valid[:, 1] = self._back_project(ranges, gravity_body)
        self._age += 1
        return self.tensor()

    def tensor(self):
        observed = self.observed
        height = torch.where(observed, (self.height/.30).clamp(-1., 1.), 0.)
        variance = ((self.variance/VAR_MIN).log()/math.log(VAR_MAX/VAR_MIN)).clamp(0., 1.)
        return torch.stack((height, torch.where(observed, variance, 1.), observed.to(height.dtype)), dim=1)
