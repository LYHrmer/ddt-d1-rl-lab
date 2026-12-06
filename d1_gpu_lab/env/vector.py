"""Asymmetric GPU environments with isolated reset, sensor delay and parking targets."""
from dataclasses import dataclass

from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from d1_gpu_lab.assets import HARD_VOID_FLOOR_M, WHEEL_RADIUS
from d1_gpu_lab.contract import (ACTION_DIM, NOMINAL_BASE_MASS_KG, ActionFIFO, DeployIO, critic_observation,
                                 inverse_rotate, range_features)
from d1_gpu_lab.map_geometry import NOMINAL_HEIGHT, SAMPLE_TICKS
from d1_gpu_lab.perception_map import LocalElevationMap
from .config import EnvCfg
from .curriculum import Course, sample
from .rewards import edge_relaxation, reward_terms, terminated


@dataclass
class TrainingState:
    body_vel: torch.Tensor
    gravity: torch.Tensor
    ground: torch.Tensor
    support_height: torch.Tensor
    edge_relax: torch.Tensor
    contacts: torch.Tensor
    nonwheel: torch.Tensor


class D1Env(VecEnv):
    num_actions = ACTION_DIM

    def __init__(self, cfg: EnvCfg, *, physics=None):
        self.cfg, self.device = cfg, torch.device(cfg.device)
        self.num_envs, self.max_episode_length = cfg.num_envs, cfg.max_episode_length
        if physics is None:
            from d1_gpu_lab.physics import GPUPhysics

            terrain = "course" if cfg.terrain == "mixed" else cfg.terrain
            physics = GPUPhysics(cfg.num_envs, terrain, cfg.device, seed=cfg.seed)
        self.physics = physics
        self.course = Course(cfg)
        self.ids = self.course.ids
        self.io = DeployIO(cfg.num_envs, self.device, cfg.enable_perception, cfg.perception_delay)
        self.elevation_map = (LocalElevationMap(cfg.num_envs, device=self.device, seed=cfg.seed,
                                                sensor_degradation=cfg.sensor_degradation)
                              if cfg.perception == "ame2_map" else None)
        self._sensor_tick = 0
        self.fifo = ActionFIFO(cfg.num_envs, self.device, cfg.fixed_action_delay)
        self.episode_length_buf = torch.zeros_like(self.ids)
        self.friction = torch.ones(cfg.num_envs, device=self.device)
        self.mass_factor = torch.ones_like(self.friction)
        self.kp_factor = torch.ones_like(self.friction)
        self.kd_factor = torch.ones_like(self.friction)
        self.com_offset = torch.zeros(cfg.num_envs, 3, device=self.device)
        self.push_force = torch.zeros_like(self.com_offset)
        self.push_phase = torch.zeros_like(self.ids)
        self.down = torch.tensor([0., 0., -1.], device=self.device)
        self._obs = None
        self.reset()

    def _domain(self, ids):
        cfg = self.cfg.domain
        draw = sample(ids, self.course.episode[ids], self.cfg.seed, 51, 11)

        def rescale(index, bounds):
            return bounds[0] + (bounds[1]-bounds[0])*draw[:, index]

        self.friction[ids] = rescale(0, cfg.ground_friction) if cfg.vary_friction else 1.
        self.mass_factor[ids] = rescale(1, cfg.base_mass_factor) if cfg.vary_mass else 1.
        limit = self.com_offset.new_tensor(cfg.max_com_offset_m)
        self.com_offset[ids] = (draw[:, 2:5]*2.-1.)*limit if cfg.vary_com else 0.
        self.kp_factor[ids] = rescale(5, cfg.pd_factor) if cfg.vary_pd else 1.
        self.kd_factor[ids] = rescale(6, cfg.pd_factor) if cfg.vary_pd else 1.
        self.push_phase[ids] = (draw[:, 7]*cfg.push_interval_ticks).long()
        angle, magnitude = draw[:, 8]*(2.*torch.pi), draw[:, 9]*cfg.peak_push_n
        self.push_force[ids, 0] = magnitude*torch.cos(angle)
        self.push_force[ids, 1] = magnitude*torch.sin(angle)
        if cfg.vary_friction or cfg.vary_mass or cfg.vary_com:
            self.physics.randomize(ids, self.friction[ids], self.mass_factor[ids], self.com_offset[ids])
        return (draw[:, 10]*3.).long() if cfg.vary_delay else self.cfg.fixed_action_delay

    def _reset_dynamics(self, ids):
        lanes = self.course.reset(ids)
        delay = self._domain(ids) if self.cfg.domain_randomization else self.cfg.fixed_action_delay
        self.fifo.reset(ids, delay)
        self.io.reset(ids)
        if self.elevation_map is not None:
            # Keep the sensor on a common 10 Hz clock across asynchronous resets.
            self.elevation_map.reset(ids, sample_phase=self._sensor_tick % SAMPLE_TICKS)
        self.episode_length_buf[ids] = 0
        self.physics.reset(ids, lanes=lanes if self.cfg.terrain in ("mixed", "course", "hard_course") else None)

    def _training_state(self):
        p, v = self.physics.qpos, self.physics.qvel
        contacts, nonwheel, _ = self.physics.contacts()
        ground = self.physics.ground_samples()
        footprint = ground
        if self.cfg.terrain == "hard_course":
            # X = [-0.30, 0.40] m. The 100 mm pitch detects the 160 mm gap
            # even when the original four probes straddle it on equal-height lips.
            grid = self.physics.critic_elevation()
            # Cells past the finite road describe a void. Reserve the same depth
            # as the hard-course pit, expressed in the grid's height datum.
            void_height = NOMINAL_HEIGHT + HARD_VOID_FLOOR_M - p[:, 2, None, None]
            filled = torch.where(torch.isnan(grid), void_height, grid)
            footprint = filled[:, 1:9].flatten(1)
            ground = filled.flatten(1)
        low, high = torch.aminmax(footprint, dim=1)
        support_height = p[:, 2] - self.physics.wheel_center_heights().mean(dim=-1) + WHEEL_RADIUS
        return TrainingState(inverse_rotate(p[:, 3:7], v[:, :3]), inverse_rotate(p[:, 3:7], self.down),
                             ground, support_height, edge_relaxation(high-low), contacts, nonwheel)

    def _observation(self, training, ids=None):
        # Only these hardware-observable channels reach DeployIO. Absolute ground/contact/linear velocity
        # are packed below, after the actor has been constructed, into a separate RSL observation group.
        rows = slice(None) if ids is None else ids
        qpos, qvel = self.physics.qpos, self.physics.qvel
        ray_args = range_features(self.physics.rays()[rows]) if self.cfg.enable_perception else ()
        actor = self.io.observe(qvel[rows, 3:6], qpos[rows, 3:7], self.command[rows], qpos[rows, 7:],
                                qvel[rows, 6:], self.fifo.last_clipped[rows], *ray_args, ids=ids)
        result = {"actor": actor}
        if self.elevation_map is not None:
            if ids is None:
                depth = self.physics.depth_rays() if self._sensor_tick % SAMPLE_TICKS == 0 else None
                result["actor_map"] = self.elevation_map.update(qvel[:, 9::4], qvel[:, 3:6], training.gravity, depth)
                self._sensor_tick += 1
            else:
                result["actor_map"] = self.elevation_map.tensor()[rows]
        critic = critic_observation(actor, training.body_vel[rows], training.contacts[rows],
                                   self.physics.wheel_clearance()[rows], self.friction[rows],
                                   self.mass_factor[rows]*NOMINAL_BASE_MASS_KG, self.com_offset[rows],
                                   self.kp_factor[rows], self.kd_factor[rows], self.fifo.latency[rows],
                                   training.ground[rows])
        result["critic"] = critic
        return TensorDict(result, batch_size=[len(actor)], device=self.device)

    def reset(self, ids=None):
        selected = self.ids if ids is None else torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if ids is None:
            self._sensor_tick = 0
        if len(selected):
            self._reset_dynamics(selected)
            self.command = self.course.command(self.episode_length_buf)
            samples = self._observation(self._training_state(), ids=None if ids is None else selected)
            if ids is None:
                self._obs = samples
            else:
                self._obs[selected] = samples
        return self._obs

    def get_observations(self):
        # Repeated queries must not advance the filter, observation history or delayed ranges.
        return self._obs

    def step(self, actions):
        p, v = self.physics.qpos, self.physics.qvel
        hard_course = self.cfg.terrain == "hard_course"
        parked = (self.command == 0.).all(dim=-1)
        previous_issued = self.fifo.last_clipped.clone()
        applied = self.fifo.push(actions)
        domain = self.cfg.domain
        if self.cfg.domain_randomization and domain.use_pushes:
            active = (self.episode_length_buf+self.push_phase) % domain.push_interval_ticks == 0
            # xfrc_applied persists in MuJoCo. Zero it again on the next policy tick.
            self.physics.push(self.ids, self.push_force*active[:, None])
        self.physics.advance(applied, self.kp_factor, self.kd_factor)
        bad_phys = ~(torch.isfinite(p).all(dim=-1) & torch.isfinite(v).all(dim=-1))
        state = self._training_state()
        bad_state = ~(torch.isfinite(state.body_vel).all(dim=-1) & torch.isfinite(state.gravity).all(dim=-1)
                      & torch.isfinite(state.support_height) & torch.isfinite(state.edge_relax)
                      & torch.isfinite(state.ground).all(dim=-1))
        bad_env = bad_phys | bad_state
        nan_resets = int(bad_env.sum().item())
        if nan_resets and nan_resets <= 4:
            # Sanitize isolated float32 solver divergence before computing per-env rewards, then reset immediately.
            safe_vel = torch.where(bad_env[:, None], 0., state.body_vel)
            safe_gyro = torch.where(bad_env[:, None], 0., v[:, 3:6])
            safe_h = torch.where(bad_env, self.cfg.rewards.nominal_base_height_m, state.support_height)
            safe_relax = torch.where(bad_env, 0., state.edge_relax)
            safe_g = torch.where(bad_env[:, None], self.down, state.gravity)
            safe_q = torch.where(bad_env[:, None], 0., p[:, 7:])
            safe_dq = torch.where(bad_env[:, None], 0., v[:, 6:])
            safe_ctrl = torch.where(bad_env[:, None], 0., self.physics.ctrl)
            failed = terminated(self.cfg.rewards, safe_h, safe_g, state.nonwheel, edge_relax=safe_relax) | bad_env
            terms = reward_terms(self.cfg.rewards, self.command, safe_vel, safe_gyro, safe_h,
                                 safe_g, safe_q, safe_dq, safe_ctrl, self.fifo.last_clipped,
                                 previous_issued, state.nonwheel & ~bad_env, failed, edge_relax=safe_relax,
                                 hard_course=hard_course)
            for key, values in terms.items():
                if key != "failure_termination":
                    terms[key] = torch.where(bad_env, 0., values)
            record_cmd = torch.where(bad_env[:, None], 0., self.command)
            self.course.record(record_cmd, safe_vel)
        else:
            failed = terminated(self.cfg.rewards, state.support_height, state.gravity, state.nonwheel,
                                edge_relax=state.edge_relax)
            terms = reward_terms(self.cfg.rewards, self.command, state.body_vel, v[:, 3:6], state.support_height,
                                 state.gravity, p[:, 7:], v[:, 6:], self.physics.ctrl, self.fifo.last_clipped,
                                 previous_issued, state.nonwheel, failed, edge_relax=state.edge_relax,
                                 hard_course=hard_course)
            self.course.record(self.command, state.body_vel)
        reward = torch.stack(list(terms.values())).sum(dim=0)
        self.episode_length_buf += 1
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~failed
        # Keep wheels strictly inside the 1.65 m lane half-width protected by road_contact.py.
        if getattr(self.physics, "local_course", False):
            out_of_lane = (p[:, 1].abs() > .95) & ~failed & ~timeout
        else:
            out_of_lane = torch.zeros_like(failed)
        truncated = timeout | out_of_lane
        done = failed | truncated
        finished = done.nonzero(as_tuple=True)[0]
        if len(finished):
            self.course.finish(finished, timeout[finished], failed[finished])
            self._reset_dynamics(finished)
            state = self._training_state()
        self.command = self.course.command(self.episode_length_buf)
        self._obs = self._observation(state)
        extras = {"reward_terms": terms, "time_outs": truncated,
                  "log": {"/rewards/"+name: values.mean() for name, values in terms.items()},
                  "zero_command": parked, "nonfinite_resets": nan_resets}
        return self._obs, reward, done, extras
