"""Per-decision reward contributions, with a separate one-shot failure cost."""
import math

import torch

from d1_gpu_lab.contract import DEFAULT_Q, POLICY_DT, TORQUE_LIMIT


PARKING_PENALTIES = ("parking_speed", "parking_wheel_vel", "parking_yaw")


def edge_relaxation(edge_span):
    """Apply a smooth transition as local terrain relief grows from 20 to 60 mm."""
    fraction = ((edge_span - .02)/.04).clamp(0., 1.)
    return fraction.square()*(3. - 2.*fraction)


def reward_terms(cfg, command, body_velocity, gyro_body, support_height, gravity_body, joint_q, joint_dq,
                 torque, issued, previous_issued, nonwheel, failed, *, edge_relax=0., hard_course=False):
    speed_error = (command[:, :2] - body_velocity[:, :2]).square().sum(dim=-1)
    parked = (command == 0.).all(dim=-1)
    horizontal_speed_sq = body_velocity[:, :2].square().sum(dim=-1)
    leg_offset = joint_q.reshape(-1, 4, 4)[..., :3] - joint_q.new_tensor(DEFAULT_Q[:3])
    hip, thigh, knee = leg_offset.square().unbind(dim=-1)
    posture = (cfg.hip_posture_weight*hip + thigh + knee).mean(dim=-1) / 3.
    loss_of_height = (cfg.nominal_base_height_m-support_height).clamp_min(0.)
    leg_support = knee.mean(dim=-1) + 4.*loss_of_height.square()
    yaw_rate = gyro_body[:, 2]
    yaw_error = (command[:, 2]-yaw_rate).square()
    yaw_tolerance = .25*(1. + .25*command[:, 2].abs())
    stillness = .5*(torch.exp(-horizontal_speed_sq/.0025) + torch.exp(-yaw_rate.square()/.0025))
    drive_scale = (command[:, 0].abs()/1.5).clamp(0., 1.)
    height_weight = 1.-.85*edge_relax
    leg_weight = height_weight if hard_course else 1.
    parts = dict(lin_tracking=torch.exp(-speed_error/.25), yaw_tracking=torch.exp(-yaw_error/yaw_tolerance),
                 parking_speed=torch.where(parked, horizontal_speed_sq, 0.),
                 parking_stillness=parked*stillness,
                 parking_wheel_vel=torch.where(parked, joint_dq[:, 3::4].square().mean(dim=-1), 0.),
                 parking_yaw=torch.where(parked, yaw_rate.square(), 0.),
                 base_height=height_weight*(support_height-cfg.nominal_base_height_m).square(),
                 attitude=(gravity_body[:, 2]+1.).clamp_min(0.),
                 leg_posture=leg_weight*posture,
                 high_speed_leg_support=torch.where(drive_scale > 0., leg_weight*leg_support*drive_scale, 0.),
                 torque=(torque/torque.new_tensor(TORQUE_LIMIT)).square().mean(dim=-1),
                 action_rate=(issued-previous_issued).square().mean(dim=-1),
                 nonwheel_contact=nonwheel.float())
    rate_floor = -2. if hard_course else -1.
    terms = {name: (value*getattr(cfg, name)).clamp_min(-12. if hard_course and name in PARKING_PENALTIES
                                                      else rate_floor)*POLICY_DT
             for name, value in parts.items()}
    terms["failure_termination"] = cfg.failure_termination * failed.to(joint_q.dtype)
    return terms


def terminated(cfg, support_height, gravity_body, nonwheel, *, edge_relax=0.):
    flat_min = cfg.minimum_base_height_m
    edge_min = min(flat_min, cfg.edge_minimum_base_height_m)
    minimum = flat_min + edge_relax*(edge_min-flat_min)
    fallen = (support_height < minimum) | (gravity_body[:, 2] > -math.cos(cfg.maximum_tilt_rad))
    return fallen | (cfg.terminate_on_nonwheel & nonwheel)
