"""Per-decision reward contributions, with a separate one-shot failure cost."""
import math

import torch

from d1_gpu_lab.contract import DEFAULT_Q, POLICY_DT, TORQUE_LIMIT


def reward_terms(cfg, command, body_velocity, gyro_body, base_height_agl, gravity_body, joint_q, joint_dq,
                 torque, issued, previous_issued, nonwheel, failed):
    speed_error = (command[:, :2] - body_velocity[:, :2]).square().sum(dim=-1)
    parked = (command == 0.).all(dim=-1)
    horizontal_speed_sq = body_velocity[:, :2].square().sum(dim=-1)
    leg_offset = joint_q.reshape(-1, 4, 4)[..., :3] - joint_q.new_tensor(DEFAULT_Q[:3])
    hip, thigh, knee = leg_offset.square().unbind(dim=-1)
    posture = (cfg.hip_posture_weight*hip + thigh + knee).mean(dim=-1) / 3.
    loss_of_height = (cfg.nominal_base_height_m-base_height_agl).clamp_min(0.)
    leg_support = knee.mean(dim=-1) + 4.*loss_of_height.square()
    yaw_error = (command[:, 2]-gyro_body[:, 2]).square()
    parts = dict(lin_tracking=torch.exp(-speed_error/.25), yaw_tracking=torch.exp(-yaw_error/.36),
                 parking_speed=parked*horizontal_speed_sq,
                 parking_stillness=parked*torch.exp(-horizontal_speed_sq/.0025),
                 parking_wheel_vel=parked*joint_dq[:, 3::4].square().mean(dim=-1),
                 parking_yaw=parked*gyro_body[:, 2].square(),
                 base_height=(base_height_agl-cfg.nominal_base_height_m).square(),
                 attitude=(gravity_body[:, 2]+1.).clamp_min(0.),
                 leg_posture=posture,
                 high_speed_leg_support=leg_support*(command[:, 0].abs()/1.5).clamp(0., 1.),
                 torque=(torque/torque.new_tensor(TORQUE_LIMIT)).square().mean(dim=-1),
                 action_rate=(issued-previous_issued).square().mean(dim=-1),
                 nonwheel_contact=nonwheel.float())
    terms = {k: v*(getattr(cfg, k)*POLICY_DT) for k, v in parts.items()}
    terms["failure_termination"] = cfg.failure_termination * failed.to(joint_q.dtype)
    return terms


def terminated(cfg, base_height_agl, gravity_body, nonwheel):
    fallen = (base_height_agl < cfg.minimum_base_height_m) | (gravity_body[:, 2] > -math.cos(cfg.maximum_tilt_rad))
    return fallen | (cfg.terminate_on_nonwheel & nonwheel)
