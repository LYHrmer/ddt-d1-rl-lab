"""Asymmetric GPU environments with isolated reset, sensor delay and parking targets."""
from dataclasses import dataclass

from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from d1_gpu_lab.contract import (ACTION_DIM, NOMINAL_BASE_MASS_KG, ActionFIFO, DeployIO, critic_observation,
                                 inverse_rotate, range_features)
from .config import EnvCfg
from .curriculum import Course, sample
from .rewards import reward_terms, terminated


@dataclass
class TrainingState:
    body_vel: torch.Tensor
    gravity: torch.Tensor
    ground: torch.Tensor
    base_height_agl: torch.Tensor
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
        self.fifo = ActionFIFO(cfg.num_envs, self.device, cfg.fixed_action_delay)
        self.episode_length_buf = torch.zeros_like(self.ids)
        self.parked = torch.zeros(cfg.num_envs, dtype=torch.bool, device=self.device)
        self.parking_anchor = torch.zeros(cfg.num_envs, 2, device=self.device)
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
        self.episode_length_buf[ids] = 0
        self.physics.reset(ids, lanes=lanes if self.cfg.terrain in ("mixed", "course") else None)
        self.parked[ids] = False
        self.parking_anchor[ids] = self.physics.qpos[ids, :2]

    def _training_state(self):
        p, v = self.physics.qpos, self.physics.qvel
        contacts, nonwheel, _ = self.physics.contacts()
        ground = self.physics.ground_samples()
        return TrainingState(inverse_rotate(p[:, 3:7], v[:, :3]), inverse_rotate(p[:, 3:7], self.down),
                             ground, p[:, 2] - ground.mean(dim=-1), contacts, nonwheel)

    def _observation(self, training, ids=None):
        # Only these hardware-observable channels reach DeployIO. Absolute ground/contact/linear velocity
        # are packed below, after the actor has been constructed, into a separate RSL observation group.
        rows = slice(None) if ids is None else ids
        qpos, qvel = self.physics.qpos, self.physics.qvel
        ray_args = range_features(self.physics.rays()[rows]) if self.cfg.enable_perception else ()
        actor = self.io.observe(qvel[rows, 3:6], qpos[rows, 3:7], self.command[rows], qpos[rows, 7:],
                                qvel[rows, 6:], self.fifo.last_clipped[rows], *ray_args, ids=ids)
        critic = critic_observation(actor, training.body_vel[rows], training.contacts[rows],
                                   self.physics.wheel_clearance()[rows], self.friction[rows],
                                   self.mass_factor[rows]*NOMINAL_BASE_MASS_KG, self.com_offset[rows],
                                   self.kp_factor[rows], self.kd_factor[rows], self.fifo.latency[rows],
                                   training.ground[rows])
        return TensorDict({"actor": actor, "critic": critic}, batch_size=[len(actor)], device=self.device)

    def reset(self, ids=None):
        selected = self.ids if ids is None else torch.as_tensor(ids, dtype=torch.long, device=self.device)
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
        parked = (self.command == 0.).all(dim=-1)
        entered = parked & ~self.parked
        self.parking_anchor = torch.where(entered[:, None], p[:, :2], self.parking_anchor)
        self.parked.copy_(parked)
        previous_issued = self.fifo.last_clipped.clone()
        applied = self.fifo.push(actions)
        domain = self.cfg.domain
        if self.cfg.domain_randomization and domain.use_pushes:
            active = (self.episode_length_buf+self.push_phase) % domain.push_interval_ticks == 0
            # xfrc_applied persists in MuJoCo. Zero it again on the next policy tick.
            self.physics.push(self.ids, self.push_force*active[:, None])
        self.physics.advance(applied, self.kp_factor, self.kd_factor)
        state = self._training_state()
        terms = reward_terms(self.cfg.rewards, self.command, state.body_vel, v[:, 3:6], p[:, :2],
                             self.parking_anchor, state.base_height_agl, state.gravity, p[:, 7:],
                             self.physics.ctrl, self.fifo.last_clipped, previous_issued, state.nonwheel)
        reward = torch.stack(list(terms.values())).sum(dim=0)
        self.course.record(self.command, state.body_vel)
        self.episode_length_buf += 1
        failed = terminated(self.cfg.rewards, state.base_height_agl, state.gravity, state.nonwheel)
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | timeout
        finished = done.nonzero(as_tuple=True)[0]
        if len(finished):
            self.course.finish(finished, timeout[finished])
            self._reset_dynamics(finished)
            state = self._training_state()
        self.command = self.course.command(self.episode_length_buf)
        self._obs = self._observation(state)
        extras = {"reward_terms": terms, "time_outs": timeout,
                  "log": {"/rewards/"+name: values.mean() for name, values in terms.items()},
                  "zero_command": parked}
        return self._obs, reward, done, extras
