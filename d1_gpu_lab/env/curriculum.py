"""Deterministic per-environment sampling for speed, terrain and parking transitions."""
import torch


# Each row indexes a physically distinct lane built by assets.model.
# The first occurrence of a new feature is easy. Repetition of easy lanes defines their sampling weight.
LANES = ((0,), (0, 1, 4, 7), (0, 1, 2, 4, 5, 7, 8, 9), tuple(range(11)))
FORWARD_LIMIT = (.70, 1.50, 1.75, 2.)
REVERSE_LIMIT = (.35, .65, .85, 1.)
OBSTACLE_ZERO_FRACTION = .05
OBSTACLE_TURN_DRIVE_FRACTION = .15/(1.-OBSTACLE_ZERO_FRACTION)


def sample(ids, episodes, seed, stream, width, cycle=0):
    """Hash the environment, episode, cycle and channel, so a neighbour's resets cannot shift this stream."""
    column = torch.arange(width, dtype=torch.int64, device=ids.device)
    counter = ids*73856093 + episodes*19349663 + (seed % 2147483647)*83492791 + stream*104729 + cycle*65537
    v = (counter[:, None] + column*2654435761) & 0x7fffffff
    for _ in range(2):
        v = ((v ^ (v >> 16)) * 73244475) & 0x7fffffff
    return ((v ^ (v >> 16)) >> 7).float() * (1. / (1 << 24))


class Course:
    def __init__(self, cfg):
        self.cfg, self.settings = cfg, cfg.commands
        n, device = cfg.num_envs, cfg.device
        self.ids = torch.arange(n, device=device)
        self.episode = torch.full((n,), -1, dtype=torch.int64, device=device)
        self.level = torch.full((n,), cfg.commands.initial_level, dtype=torch.long, device=device)
        self.phase0 = torch.zeros_like(self.level)
        self.lane = torch.zeros_like(self.level)
        self.track_sum = torch.zeros(n, device=device)
        self.track_count = torch.zeros(n, device=device)
        self.vmax = torch.tensor(FORWARD_LIMIT, device=device)
        self.reverse = torch.tensor(REVERSE_LIMIT, device=device)
        lanes = LANES
        if cfg.terrain == "hard_course":
            from d1_gpu_lab.assets import HARD_LANES

            lanes = HARD_LANES
        width = max(map(len, lanes))
        self.lane_count = torch.tensor([len(row) for row in lanes], device=device)
        self.lane_map = torch.tensor([list(row) + [0]*(width-len(row)) for row in lanes], device=device)

    def reset(self, ids):
        self.episode[ids] += 1
        self.track_sum[ids] = 0.
        self.track_count[ids] = 0.
        fractions = sample(ids, self.episode[ids], self.cfg.seed, 11, 2)
        self.phase0[ids] = (fractions[:, 0]*self.settings.cycle_ticks).long()
        level = self.level[ids]
        lane_slot = (fractions[:, 1]*self.lane_count[level]).long()
        assigned = self.lane_map[level, lane_slot]
        self.lane[ids] = assigned
        return assigned

    def _drive_ticks(self):
        c = self.settings
        flat = c.cycle_ticks - c.zero_ticks
        if self.cfg.terrain != "hard_course":
            return flat
        obstacle = c.cycle_ticks - round(c.cycle_ticks * OBSTACLE_ZERO_FRACTION)
        return torch.where(self.lane == 0, flat, obstacle)

    def _drive_target(self, counter):
        draw = sample(self.ids, self.episode, self.cfg.seed, 23, 5, counter)
        mode = draw[:, 2]
        vmax = torch.where(draw[:, 0] < .80, self.vmax[self.level], -self.reverse[self.level])
        vx = torch.where(mode < .85, (.25+.75*draw[:, 1])*vmax, 0.)
        yaw = 2.*draw[:, 3]-1.
        turn = torch.where(yaw < 0., -1., 1.)*(.15 + 1.35*yaw.abs())
        wz = torch.where(mode < .40, 0., turn)
        last_slot = counter % self.settings.drive_segments == self.settings.drive_segments-1
        fast_stop = last_slot & (draw[:, 4] < .50)
        vx = torch.where(fast_stop, (.65+.35*draw[:, 1])*self.vmax[self.level], vx)
        wz = torch.where(fast_stop, 0., wz)
        if self.cfg.terrain == "hard_course":
            obstacle = self.lane != 0
            vx = torch.where(obstacle, (.25+.75*draw[:, 1])*self.vmax[self.level], vx)
            obstacle_yaw = torch.where(mode < OBSTACLE_TURN_DRIVE_FRACTION, .40*yaw, 0.)
            wz = torch.where(obstacle, obstacle_yaw, wz)
        return torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)

    def segment(self, age):
        """Return the sampled command segment (the last segment is always parked)."""
        c = self.settings
        phase = (age + self.phase0) % c.cycle_ticks
        return ((phase*c.drive_segments)//self._drive_ticks()).clamp_max(c.drive_segments)

    def command(self, age):
        c = self.settings
        k = age + self.phase0
        phase, cycle = k % c.cycle_ticks, k // c.cycle_ticks
        drive_ticks = self._drive_ticks()
        slot = self.segment(age).clamp_max(c.drive_segments-1)
        counter = cycle*c.drive_segments+slot
        start = (slot*drive_ticks + c.drive_segments-1)//c.drive_segments
        alpha = ((phase-start+1)/c.acceleration_ticks).clamp(0., 1.)[:, None]
        old = torch.where(slot[:, None] > 0, self._drive_target(counter-1), 0.)
        command = torch.lerp(old, self._drive_target(counter), alpha)
        # Finish the ramp-down at the start of the exact zero command segment.
        amplitude = ((drive_ticks-phase)/c.braking_ticks).clamp(0., 1.)
        return command*amplitude[:, None]

    def record(self, command, body_velocity):
        moving = command[:, 0].abs() >= .15
        self.track_sum += moving * (command[:, 0]-body_velocity[:, 0]).abs()
        self.track_count += moving

    def finish(self, ids, timeout, failed=None):
        if self.settings.curriculum:
            mae = self.track_sum[ids] / self.track_count[ids].clamp_min(1.)
            promote = timeout & (self.track_count[ids] >= 1.) & (mae <= self.settings.promotion_mae_m_s)
            demote = (~timeout) if failed is None else failed
            self.level[ids] = (self.level[ids] + promote.long() - demote.long()).clamp(0, 3)
