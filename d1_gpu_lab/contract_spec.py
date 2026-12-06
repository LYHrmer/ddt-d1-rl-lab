"""D1 deployment constants shared by the training and native evaluation encoders."""
import json
from pathlib import Path


SCHEMA = json.loads(Path(__file__).with_name("contract.schema.json").read_text())["x-d1-contract"]
AME2_SCHEMA = json.loads(Path(__file__).with_name("ame2_contract.schema.json").read_text())["x-d1-contract"]
JOINT_NAMES = tuple(SCHEMA["joint_order"])
WHEEL_INDICES = tuple(SCHEMA["wheel_indices"])
LEG_INDICES = tuple(i for i in range(16) if i not in WHEEL_INDICES)
DEFAULT_Q = tuple(SCHEMA["default_joint_q_per_leg"] * 4)
KP = tuple(SCHEMA["kp_per_leg"] * 4)
KD = tuple(SCHEMA["kd_per_leg"] * 4)
TORQUE_LIMIT = tuple(SCHEMA["torque_limit_nm_per_leg"] * 4)
ACTION_SCALE_PER_LEG = tuple(SCHEMA["action_scale_per_leg"])
HARD_ACTION_SCALE_PER_LEG = tuple(AME2_SCHEMA["hard_course_action_scale_per_leg"])
ACTION_SCALE = ACTION_SCALE_PER_LEG * 4
HARD_ACTION_SCALE = HARD_ACTION_SCALE_PER_LEG * 4
FRAME_SIZE, HISTORY, ACTION_DIM = 57, 10, 16
BODY_WIDTH = FRAME_SIZE * (1 + HISTORY)
POLICY_DT, SERVO_DT, PHYSICS_DT = .020, .004, .002
NOMINAL_BASE_MASS_KG = 22.6528
PERCEPTION_MODES = ("blind", "perceptive", "ame2_map")
