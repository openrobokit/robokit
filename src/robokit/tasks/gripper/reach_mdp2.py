"""Reach a target with the Panda's passive fingers biased closed."""

from dataclasses import replace

from robokit.env import Build
from robokit.tasks.gripper.reach import PANDA_REACH, build_scene


PANDA_REACH_MDP2 = replace(PANDA_REACH, scene=Build(build_scene, finger_target=0.0))
