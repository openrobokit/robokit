"""Unitree G1 presets: whole clips from SMPL-X, SOMA or LAFAN1 (`_sc` clear of itself); online; in a scene's mesh."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import unitree_g1
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.interaction_mesh_cost import InteractionMeshCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.humanoid_retargeting.config import (
    HumanoidContext,
    HumanoidRetargeterOfflineConfig,
    HumanoidRetargeterOnlineConfig,
    HumanoidTrajectoryConfig,
    LinkMapping,
)
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage


# each body part's Unitree G1 link; offsets and scales follow from both T-poses when a retargeter loads
G1_LINKS = {
    "pelvis": "pelvis",
    "spine3": "torso_link",
    "left_hip": "left_hip_yaw_link",
    "left_knee": "left_knee_link",
    "left_ankle": "left_ankle_roll_sphere_5_link",
    "left_shoulder": "left_shoulder_yaw_link",
    "left_elbow": "left_elbow_link",
    "left_wrist": "left_wrist_yaw_link",
    "right_hip": "right_hip_yaw_link",
    "right_knee": "right_knee_link",
    "right_ankle": "right_ankle_roll_sphere_5_link",
    "right_shoulder": "right_shoulder_yaw_link",
    "right_elbow": "right_elbow_link",
    "right_wrist": "right_wrist_yaw_link",
}

# the shoulders narrowed (rad), as GMR's and frax's: no flip into their second solution (pitch and yaw ~150°)
G1_ARM_LIMITS = {
    "left_shoulder_pitch_joint": (-3.089, 1.149),
    "left_shoulder_roll_joint": (-0.6, 2.252),
    "left_shoulder_yaw_joint": (-1.4, 2.0),
    "right_shoulder_pitch_joint": (-3.089, 1.149),
    "right_shoulder_roll_joint": (-2.252, 0.6),
    "right_shoulder_yaw_joint": (-2.0, 1.4),
}

g1_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(unitree_g1.URDF_PATH),
    collision_spheres_path=unitree_g1.COLLISION_SPHERE_PATH,
    self_collision_ignore_path=unitree_g1.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=G1_LINKS,
    joint_limits=G1_ARM_LIMITS,
)
g1_soma = dataclasses.replace(g1_smplx, skeleton=SOMA_SKELETON)
# LAFAN1 (legs 0.86 m): the shared weights
g1_lafan1 = dataclasses.replace(copy.deepcopy(g1_smplx), skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
g1_smplx_sc = copy.deepcopy(g1_smplx)
g1_smplx_sc.term("self_collision").weight = 300.0
g1_soma_sc = copy.deepcopy(g1_soma)
g1_soma_sc.term("self_collision").weight = 300.0
# one iteration a frame after each window's start
g1_lafan1 = dataclasses.replace(g1_lafan1, frame_iters=1, sigma=1.45)
# its feet are the ankle links, not the toe spheres its ankle targets sit on, down within 15 cm
g1_lafan1 = dataclasses.replace(
    g1_lafan1, foot_links=["left_ankle_roll_link", "right_ankle_roll_link"], foot_height=0.15
)
g1_lafan1.solver = dataclasses.replace(g1_lafan1.solver, rho_min=-0.1)
# on LAFAN1's dev clips: self-collision weighted heavier, smoothed a little more
g1_lafan1_sc = dataclasses.replace(copy.deepcopy(g1_lafan1), sigma=2.0)
g1_lafan1_sc.term("self_collision").weight = 1000.0
# LAFAN1 as one whole-clip objective, its defaults on the same links
g1_lafan1_trajectory = HumanoidTrajectoryConfig(
    urdf_path=str(unitree_g1.URDF_PATH),
    links=G1_LINKS,
    skeleton=LAFAN1_SKELETON,
    human_height_assumption=g1_lafan1.human_height_assumption,
)

# online, frame by frame: the G1's links at SMPL-X's joints; its scene and self-collision terms start at zero weight
g1_smplx_online = HumanoidRetargeterOnlineConfig(
    urdf_path=str(unitree_g1.URDF_PATH),
    collision_spheres_path=unitree_g1.COLLISION_SPHERE_PATH,
    self_collision_ignore_path=unitree_g1.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links={**G1_LINKS, "left_ankle": "left_ankle_roll_link", "right_ankle": "right_ankle_roll_link"},  # (not toes)
    hold_height=0.13,  # ankle targets held where they land: feet slip less
)
g1_smplx_online.term("floor").height = 0.01
# on every 4th AMASS SFU clip: the ankles tracked harder and every joint smoothed more, feet skate and jerk less
g1_smplx_online.term("target").position_weight = {part: 350.0 if "ankle" in part else 200.0 for part in G1_LINKS}
g1_smplx_online.term("smoothness").weight = 12.0
# on a floor scene: the feet kept out of it (`_sc`: the limbs also out of each other)
g1_smplx_online_floor = copy.deepcopy(g1_smplx_online)
g1_smplx_online_floor.term("collision").weight, g1_smplx_online_floor.term("collision").margin = 1000.0, 0.0
g1_smplx_online_sc = copy.deepcopy(g1_smplx_online_floor)
g1_smplx_online_sc.term("self_collision").weight = 400.0  # (200 since #801's per-link rotations: limbs 1.03 cm deep)

# online, frame by frame: the G1's links at SMPL-H's joints, kept in the human's mesh of joints and object points
g1_interaction = HumanoidRetargeterOnlineConfig(
    urdf_path=str(unitree_g1.URDF_PATH),
    collision_spheres_path=str(unitree_g1.COLLISION_SPHERE_PATH),
    human_root_name="Pelvis",
    link_mapping={
        "pelvis_contour_link": LinkMapping("Pelvis"),
        "left_hip_pitch_link": LinkMapping("L_Hip"),
        "right_hip_pitch_link": LinkMapping("R_Hip"),
        "left_knee_link": LinkMapping("L_Knee"),
        "right_knee_link": LinkMapping("R_Knee"),
        "left_shoulder_roll_link": LinkMapping("L_Shoulder"),
        "right_shoulder_roll_link": LinkMapping("R_Shoulder"),
        "left_elbow_link": LinkMapping("L_Elbow"),
        "right_elbow_link": LinkMapping("R_Elbow"),
        "left_ankle_intermediate_1_link": LinkMapping("L_Ankle"),
        "right_ankle_intermediate_1_link": LinkMapping("R_Ankle"),
        "left_ankle_roll_sphere_5_link": LinkMapping("L_Toe"),
        "right_ankle_roll_sphere_5_link": LinkMapping("R_Toe"),
        "left_rubber_hand_link": LinkMapping("L_Wrist"),
        "right_rubber_hand_link": LinkMapping("R_Wrist"),
    },
    terms=[  # no per-link targets: the interaction term tracks the human
        PositionLimit(weight=30.0, residual_mode="abs", frame=HumanoidContext.FRAME, name="position_limit"),
        ConfigurationCost(rest_q="midrange", weight=0.0, name="rest"),
        SmoothnessCost(prev_var=HumanoidContext.PREVIOUS_STATE, weight=20.0, base_weight=1.0, name="smoothness"),
        SceneCollisionCost(scene=HumanoidContext.SCENE, weight=200.0, margin=0.012, name="collision"),
        SelfCollisionCost(weight=0.0, margin=0.01, name="self_collision"),
    ],
    interaction_terms=[
        InteractionMeshCost(robot_link_indices=HumanoidContext.TARGET_LINKS, weight=100.0, name="interaction")
    ],
    velocity_clamp_scale=0.0,
    solver=PopulationSolverConfig(
        stages=[Stage(30, optimizer=LMOptimizerConfig(lm_lambda=1.0))], cuda_graph_mode="none"
    ),
)
# `g1_interaction` on the sphere-hand G1, its links at the climbing mocap's joints, over terrain
g1_climb = dataclasses.replace(
    copy.deepcopy(g1_interaction),
    urdf_path=str(unitree_g1.URDF_SPHEREHAND_PATH),
    collision_spheres_path=str(unitree_g1.COLLISION_SPHERE_FULL_BODY_SPHEREHAND_PATH),
    human_root_name="Spine1",
    link_mapping={
        "pelvis_contour_link": LinkMapping("Spine1"),
        "left_hip_pitch_link": LinkMapping("LeftUpLeg"),
        "right_hip_pitch_link": LinkMapping("RightUpLeg"),
        "left_knee_link": LinkMapping("LeftLeg"),
        "right_knee_link": LinkMapping("RightLeg"),
        "left_shoulder_roll_link": LinkMapping("LeftArm"),
        "right_shoulder_roll_link": LinkMapping("RightArm"),
        "left_elbow_link": LinkMapping("LeftForeArm"),
        "right_elbow_link": LinkMapping("RightForeArm"),
        "left_ankle_intermediate_1_link": LinkMapping("LeftFoot"),
        "right_ankle_intermediate_1_link": LinkMapping("RightFoot"),
        "left_ankle_roll_sphere_5_link": LinkMapping("LeftToeBase"),
        "right_ankle_roll_sphere_5_link": LinkMapping("RightToeBase"),
        "left_sphere_hand_link": LinkMapping("LeftHandMiddle3"),
        "right_sphere_hand_link": LinkMapping("RightHandMiddle3"),
    },
)


__all__ = [
    "G1_LINKS",
    "g1_climb",
    "g1_interaction",
    "g1_lafan1",
    "g1_lafan1_sc",
    "g1_lafan1_trajectory",
    "g1_smplx",
    "g1_smplx_online",
    "g1_smplx_online_floor",
    "g1_smplx_online_sc",
    "g1_smplx_sc",
    "g1_soma",
    "g1_soma_sc",
]
