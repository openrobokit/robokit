# Quickstart

## Try it without installing

Run this to start the interactive IK gallery:

```shell
uvx --from robokit python -m robokit.gallery.ik
```

Drag targets, switch robots, and adjust weights. Replace `ik` with any gallery below.

| ![IK target tracking and robot switching](https://openrobokit.com/assets/docs/robokit/assets/gallery/ik.webp) | ![Humanoid tracking hand targets while balancing](https://openrobokit.com/assets/docs/robokit/assets/gallery/ik_legged.webp) | ![Motion planning around a shelf](https://openrobokit.com/assets/docs/robokit/assets/gallery/motion_plan.webp) |
| --- | --- | --- |
| **`ik`** Drag targets and tune IK weights. | **`ik_legged`** Balance humanoids and quadrupeds. | **`motion_plan`** Plan motions around obstacles. |

| ![Human motion retargeted to a G1 humanoid](https://openrobokit.com/assets/docs/robokit/assets/gallery/humanoid_retargeting.webp) | ![Humanoid moving a clothes stand with contact constraints](https://openrobokit.com/assets/docs/robokit/assets/gallery/humanoid_retargeting_contact.webp) | ![Hand-object retargeting across DexMachina, GigaHands, and OakInk2](https://openrobokit.com/assets/docs/robokit/assets/gallery/hand_retargeting_contact.webp) |
| --- | --- | --- |
| **`humanoid_retargeting`** Retarget human motion to humanoids. | **`humanoid_retargeting_contact`** Retarget humanoids with object contacts. | **`hand_retargeting_contact`** Retarget hands with object contacts. |

| ![XHand on an xArm7 replaying a captured hand motion](https://openrobokit.com/assets/docs/robokit/assets/gallery/hand_retargeting.webp) | ![KUKA iiwa arm moving through a smooth joint motion](https://openrobokit.com/assets/docs/robokit/assets/gallery/robot_models.webp) | ![A ParaHome cutting-board clip retargeted whole-body](https://openrobokit.com/assets/docs/robokit/assets/gallery/full_body_retargeting.webp) |
| --- | --- | --- |
| **`hand_retargeting`** Retarget hands onto any base, online or offline. | **`robot_models`** Browse robots, collision spheres, and frames. | **`full_body_retargeting`** Retarget whole-body human-object interaction. |

## Solve one IK problem

After [installing](installation.md), this is the whole program:

```python
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.helpers.ik import IKSolver, presets
from robokit.robo import Robot

robot = Robot.load(load_robot_description("panda_description"))
ik = IKSolver(presets.basic, robot=robot, target_links="panda_hand")

T_world_target = [0.5, 0.2, 0.5, 0.0, 0.0, 1.0, 0.0]  # x, y, z, qw, qx, qy, qz
state = ik.solve_numpy(T_world_target)
print(state.q.numpy()[0])  # joint positions
```

`IK` uses the GPU when one is visible, else the CPU.

## More examples

Galleries are interactive demos. For code to copy, open a runnable script below.
Paths are relative to [`src/robokit/examples`](../../src/robokit/examples/).

| Directory | Scripts |
| --- | --- |
| [`ik`](../../src/robokit/examples/optimization/ik/) | [`01_basic.py`](../../src/robokit/examples/optimization/ik/01_basic.py), [`02_smooth.py`](../../src/robokit/examples/optimization/ik/02_smooth.py), [`03_batch.py`](../../src/robokit/examples/optimization/ik/03_batch.py), [`04_torch.py`](../../src/robokit/examples/optimization/ik/04_torch.py), [`05_bimanual.py`](../../src/robokit/examples/optimization/ik/05_bimanual.py), [`06_mobile.py`](../../src/robokit/examples/optimization/ik/06_mobile.py), [`07_mimic_joints.py`](../../src/robokit/examples/optimization/ik/07_mimic_joints.py), [`08_collision.py`](../../src/robokit/examples/optimization/ik/08_collision.py), [`09_self_collision.py`](../../src/robokit/examples/optimization/ik/09_self_collision.py), [`10_humanoid.py`](../../src/robokit/examples/optimization/ik/10_humanoid.py), [`11_manipulability.py`](../../src/robokit/examples/optimization/ik/11_manipulability.py), [`12_heterogeneous_collision.py`](../../src/robokit/examples/optimization/ik/12_heterogeneous_collision.py) |
| [`motion_plan`](../../src/robokit/examples/optimization/motion_plan/) | [`01_mppi_replan.py`](../../src/robokit/examples/optimization/motion_plan/01_mppi_replan.py), [`02_lbfgs.py`](../../src/robokit/examples/optimization/motion_plan/02_lbfgs.py), [`03_batch.py`](../../src/robokit/examples/optimization/motion_plan/03_batch.py), [`04_lbfgs_replan.py`](../../src/robokit/examples/optimization/motion_plan/04_lbfgs_replan.py), [`05_q_goal.py`](../../src/robokit/examples/optimization/motion_plan/05_q_goal.py), [`06_heterogeneous.py`](../../src/robokit/examples/optimization/motion_plan/06_heterogeneous.py) |
| [`humanoid_retargeting`](../../src/robokit/examples/optimization/humanoid_retargeting/) | [`01_online.py`](../../src/robokit/examples/optimization/humanoid_retargeting/01_online.py), [`02_collision.py`](../../src/robokit/examples/optimization/humanoid_retargeting/02_collision.py), [`03_self_collision.py`](../../src/robokit/examples/optimization/humanoid_retargeting/03_self_collision.py), [`04_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/04_batch.py), [`05_online_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/05_online_batch.py), [`06_contact.py`](../../src/robokit/examples/optimization/humanoid_retargeting/06_contact.py), [`07_terrain.py`](../../src/robokit/examples/optimization/humanoid_retargeting/07_terrain.py), [`08_full_body.py`](../../src/robokit/examples/optimization/humanoid_retargeting/08_full_body.py), [`09_full_body_batch.py`](../../src/robokit/examples/optimization/humanoid_retargeting/09_full_body_batch.py), [`10_datasets.py`](../../src/robokit/examples/optimization/humanoid_retargeting/10_datasets.py) |
| [`hand_retargeting`](../../src/robokit/examples/optimization/hand_retargeting/) | [`01_online.py`](../../src/robokit/examples/optimization/hand_retargeting/01_online.py), [`02_offline.py`](../../src/robokit/examples/optimization/hand_retargeting/02_offline.py), [`03_batch.py`](../../src/robokit/examples/optimization/hand_retargeting/03_batch.py), [`04_arm.py`](../../src/robokit/examples/optimization/hand_retargeting/04_arm.py), [`05_online_batch.py`](../../src/robokit/examples/optimization/hand_retargeting/05_online_batch.py), [`06_contact.py`](../../src/robokit/examples/optimization/hand_retargeting/06_contact.py), [`07_batch_contact.py`](../../src/robokit/examples/optimization/hand_retargeting/07_batch_contact.py) |
| [`hand_eye_calibration`](../../src/robokit/examples/optimization/hand_eye_calibration/) | [`01_sim_rgb.py`](../../src/robokit/examples/optimization/hand_eye_calibration/01_sim_rgb.py), [`02_sim_mounted.py`](../../src/robokit/examples/optimization/hand_eye_calibration/02_sim_mounted.py), [`03_sim_depth.py`](../../src/robokit/examples/optimization/hand_eye_calibration/03_sim_depth.py), [`04_real_xarm.py`](../../src/robokit/examples/optimization/hand_eye_calibration/04_real_xarm.py), [`05_sim_offsets.py`](../../src/robokit/examples/optimization/hand_eye_calibration/05_sim_offsets.py), [`06_sim_qpos.py`](../../src/robokit/examples/optimization/hand_eye_calibration/06_sim_qpos.py) |
| [`grasp`](../../src/robokit/examples/optimization/grasp/) | [`01_basic.py`](../../src/robokit/examples/optimization/grasp/01_basic.py), [`02_annealed_gd.py`](../../src/robokit/examples/optimization/grasp/02_annealed_gd.py) |
| [`geom`](../../src/robokit/examples/basic/geom/) | [`01_basic.py`](../../src/robokit/examples/basic/geom/01_basic.py), [`02_robot.py`](../../src/robokit/examples/basic/geom/02_robot.py), [`03_heterogeneous_batch.py`](../../src/robokit/examples/basic/geom/03_heterogeneous_batch.py), [`04_lod.py`](../../src/robokit/examples/basic/geom/04_lod.py), [`05_depth_fusion.py`](../../src/robokit/examples/basic/geom/05_depth_fusion.py), [`06_convex_collision.py`](../../src/robokit/examples/basic/geom/06_convex_collision.py), [`07_mujoco_scene.py`](../../src/robokit/examples/basic/geom/07_mujoco_scene.py) |
| [`opt`](../../src/robokit/examples/optimization/basic/) | [`01_rosenbrock.py`](../../src/robokit/examples/optimization/basic/01_rosenbrock.py), [`02_solvers.py`](../../src/robokit/examples/optimization/basic/02_solvers.py), [`03_multi_candidate.py`](../../src/robokit/examples/optimization/basic/03_multi_candidate.py), [`04_curve_fit.py`](../../src/robokit/examples/optimization/basic/04_curve_fit.py), [`05_mpc_pendulum.py`](../../src/robokit/examples/optimization/basic/05_mpc_pendulum.py), [`06_mpc_navigation.py`](../../src/robokit/examples/optimization/basic/06_mpc_navigation.py), [`07_ilqr_pendulum.py`](../../src/robokit/examples/optimization/basic/07_ilqr_pendulum.py) |
| [`sim_mpc`](../../src/robokit/examples/optimization/sim_mpc/) | [`01_oakink.py`](../../src/robokit/examples/optimization/sim_mpc/01_oakink.py), [`02_arctic.py`](../../src/robokit/examples/optimization/sim_mpc/02_arctic.py), [`03_g1_climb.py`](../../src/robokit/examples/optimization/sim_mpc/03_g1_climb.py), [`04_g1_carry.py`](../../src/robokit/examples/optimization/sim_mpc/04_g1_carry.py), [`05_g1_amass.py`](../../src/robokit/examples/optimization/sim_mpc/05_g1_amass.py), [`06_cube.py`](../../src/robokit/examples/optimization/sim_mpc/06_cube.py), [`07_pen.py`](../../src/robokit/examples/optimization/sim_mpc/07_pen.py), [`08_coin.py`](../../src/robokit/examples/optimization/sim_mpc/08_coin.py), [`09_cap.py`](../../src/robokit/examples/optimization/sim_mpc/09_cap.py), [`10_oakink2.py`](../../src/robokit/examples/optimization/sim_mpc/10_oakink2.py), [`11_h1_jog.py`](../../src/robokit/examples/optimization/sim_mpc/11_h1_jog.py), [`12_go2_jump.py`](../../src/robokit/examples/optimization/sim_mpc/12_go2_jump.py), [`13_fr3_push.py`](../../src/robokit/examples/optimization/sim_mpc/13_fr3_push.py), [`14_fr3_balance.py`](../../src/robokit/examples/optimization/sim_mpc/14_fr3_balance.py), [`15_batch.py`](../../src/robokit/examples/optimization/sim_mpc/15_batch.py), [`16_demo_repair.py`](../../src/robokit/examples/optimization/sim_mpc/16_demo_repair.py), [`18_g1_flip.py`](../../src/robokit/examples/optimization/sim_mpc/18_g1_flip.py), [`19_screwdriver.py`](../../src/robokit/examples/optimization/sim_mpc/19_screwdriver.py), [`20_full_body.py`](../../src/robokit/examples/optimization/sim_mpc/20_full_body.py) |

Example usage:

```shell
uv run src/robokit/examples/optimization/ik/01_basic.py
```
