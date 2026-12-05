"""Configurable D1 v2 curriculum, domain and reward parameters."""
from dataclasses import dataclass, field

from d1_gpu_lab.contract_spec import PERCEPTION_MODES


@dataclass(frozen=True)
class DomainCfg:
    vary_delay: bool = True
    vary_friction: bool = True
    vary_mass: bool = True
    vary_com: bool = True
    vary_pd: bool = True
    use_pushes: bool = True
    ground_friction: tuple[float, float] = (.65, 1.2)
    base_mass_factor: tuple[float, float] = (.90, 1.10)
    max_com_offset_m: tuple[float, float, float] = (.012, .008, .008)
    pd_factor: tuple[float, float] = (.92, 1.08)
    push_interval_ticks: int = 125
    peak_push_n: float = 65.


@dataclass(frozen=True)
class RewardCfg:
    lin_tracking: float = 2.
    yaw_tracking: float = 1.2
    parking_speed: float = -3.
    parking_stillness: float = 1.5
    parking_wheel_vel: float = -.08
    parking_yaw: float = -2.5
    base_height: float = -15.
    attitude: float = -1.5
    leg_posture: float = -1.
    hip_posture_weight: float = 3.
    high_speed_leg_support: float = -1.5
    torque: float = -.06
    action_rate: float = -.08
    nonwheel_contact: float = -10.
    failure_termination: float = -2.
    terminate_on_nonwheel: bool = True
    nominal_base_height_m: float = .452374
    minimum_base_height_m: float = .25
    edge_minimum_base_height_m: float = .18
    maximum_tilt_rad: float = .90


@dataclass(frozen=True)
class CommandCfg:
    cycle_ticks: int = 500
    zero_ticks: int = 90
    drive_segments: int = 5
    braking_ticks: int = 25
    acceleration_ticks: int = 6
    initial_level: int = 0
    curriculum: bool = True
    promotion_mae_m_s: float = .40


@dataclass(frozen=True)
class EnvCfg:
    num_envs: int = 256
    device: str = "cuda:0"
    seed: int = 1
    enable_perception: bool = False
    perception_delay: int = 2
    terrain: str = "mixed"
    max_episode_length: int = 500
    domain_randomization: bool = True
    fixed_action_delay: int = 1
    domain: DomainCfg = field(default_factory=DomainCfg)
    rewards: RewardCfg = field(default_factory=RewardCfg)
    commands: CommandCfg = field(default_factory=CommandCfg)
    perception: str | None = None
    sensor_degradation: bool = True

    def __post_init__(self):
        c, d = self.commands, self.domain
        mode = self.perception or ("perceptive" if self.enable_perception else "blind")
        if mode not in PERCEPTION_MODES or (self.enable_perception and mode != "perceptive"):
            raise ValueError("inconsistent perception mode and legacy four-ray flag")
        object.__setattr__(self, "perception", mode)
        object.__setattr__(self, "enable_perception", mode == "perceptive")
        if self.num_envs < 1 or self.max_episode_length < 1 or self.fixed_action_delay not in (0, 1, 2):
            raise ValueError("invalid environment count, horizon or action delay")
        if not 0 <= c.initial_level <= 3 or c.cycle_ticks < 2 or not .15 <= c.zero_ticks/c.cycle_ticks <= .20:
            raise ValueError("the curriculum needs a valid level and 15–20% exact zero commands")
        if c.drive_segments < 1 or not .15 <= 1/(c.drive_segments+1) <= .20:
            raise ValueError("15–20% of command segments must request a complete stop")
        if min(c.acceleration_ticks, c.braking_ticks) < 1 or c.acceleration_ticks+c.braking_ticks >= (c.cycle_ticks-c.zero_ticks)//c.drive_segments:
            raise ValueError("drive phase must contain acceleration, cruise and slowing")
        if self.terrain not in ("flat", "mixed", "course", "compound", "hard_course") or self.perception_delay < 1:
            raise ValueError("unknown terrain or invalid ray latency")
        if d.push_interval_ticks < 1 or d.peak_push_n < 0:
            raise ValueError("invalid impulse schedule")
        for low, high in (d.ground_friction, d.base_mass_factor, d.pd_factor):
            if not 0 < low <= high:
                raise ValueError("physical randomization bounds must be positive and ordered")
