# Built-in Robots & Datasets

Robot descriptions and datasets live in the HuggingFace dataset
[`openrobokit/robokit`](https://huggingface.co/datasets/openrobokit/robokit).

Assets are under their own licenses; see [license files and outstanding gaps](https://huggingface.co/datasets/openrobokit/robokit/blob/c553d83502da0d7decebaa96cfaa5e13c060dd57/LICENSES.md).

## Consuming

Import a named asset module and use its static `Path` symbols. Required files are downloaded and
cached automatically. Use `fetch()` for paths without static symbols:

```python
# docs: hide
# xdoctest: +SKIP
# docs: endhide
from robokit.assets import fetch
from robokit.assets.robots.humanoids import unitree_g1

unitree_g1.URDF_PATH
unitree_g1.COLLISION_SPHERE_PATH
fetch(["datasets/sfu/**"]) / "datasets/sfu/0005/x.npz"
# docs: hide
assert unitree_g1.URDF_PATH.is_file()
# docs: endhide
```

> [!NOTE]
> Files are pinned to one dataset commit and cached under `~/.robokit/`, so imports work offline.

### Self-collision ignore sets

Each robot lists the link pairs that always touch, so self-collision terms skip them. Each
geometry representation has its own set. Match it to your `SelfCollisionCost` representation
(`sphere` by default):

```python
# docs: hide
# xdoctest: +SKIP
from robokit.robo import Robot
from robokit.assets.robots.end_effectors import xhand

# docs: endhide
robot = Robot.load(
    xhand.URDF_PATH_RIGHT,
    load_collision_spheres=True,
    collision_spheres_path=xhand.COLLISION_SPHERE_PATH_RIGHT,
    self_collision_ignore_path=xhand.SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT,  # or CAPSULE_...
)
# docs: hide
assert robot.spec.has_collision_spheres
# docs: endhide
```

MJCF variants have only `MJ_CAPSULE_...` sets. Robots without collision spheres have no sphere set.

For asset layout and authoring, see the [Development Guide](../dev.md).

## Robots

Licenses are upstream. `—` means unavailable or unspecified. A side, such as `(right)`, means only
that side is available.

### Arms

<table>
<thead>
<tr><th>Name</th><th>Format</th><th>Source</th><th>License</th><th>Collision spheres</th><th>Self-collision ignore</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>franka_panda</code></td><td>URDF</td><td><a href="https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/assets/robots/panda/panda_v2.urdf">ManiSkill</a></td><td><a href="https://github.com/mani-skill/ManiSkill/blob/main/LICENSE">Apache-2.0</a></td><td>YAML (<a href="https://github.com/NVlabs/curobo/blob/v0.7.8/LICENSE">NVIDIA non-commercial</a>)</td><td>✓</td></tr>
<tr><td>MJCF</td><td><a href="https://github.com/google-deepmind/mujoco_menagerie">Menagerie</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_mj_description/arms/franka_panda/LICENSE">Apache-2.0</a></td><td>—</td><td>✓</td></tr>
<tr><td><code>xarm6</code></td><td>URDF</td><td><a href="https://github.com/xArm-Developer/xarm_ros">UFACTORY</a></td><td><a href="https://github.com/xArm-Developer/xarm_ros/blob/master/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td rowspan="2"><code>xarm7</code></td><td>URDF</td><td><a href="https://github.com/xArm-Developer/xarm_ros">UFACTORY</a> / <a href="https://github.com/sapien-sim/xarm7">SAPIEN</a></td><td><a href="https://github.com/xArm-Developer/xarm_ros/blob/master/LICENSE">BSD-3-Clause</a> + —</td><td>—</td><td>✓</td></tr>
<tr><td>MJCF</td><td><a href="https://github.com/google-deepmind/mujoco_menagerie">Menagerie</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_mj_description/arms/xarm7/LICENSE">BSD-3-Clause</a></td><td>—</td><td>✓</td></tr>
<tr><td><code>yumi</code></td><td>YAML</td><td>—</td><td>—</td><td>YAML</td><td>✓</td></tr>
</tbody>
</table>

### End effectors

<table>
<thead>
<tr><th>Name</th><th>Format</th><th>Source</th><th>License</th><th>Collision spheres</th><th>Self-collision ignore</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>ability_hand</code></td><td>URDF</td><td><a href="https://github.com/psyonicinc/ability-hand-api">PSYONIC</a></td><td><a href="https://github.com/psyonicinc/ability-hand-api/blob/master/LICENSE">MIT</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td>MJCF (right)</td><td>RoboKit, from the URDF</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/c40877afb70fc498ca5d7ba1b7cf02cacff479dc/robots/robot_mj_description/end_effectors/ability_hand/NOTICE.md">MIT</a></td><td>—</td><td>—</td></tr>
<tr><td rowspan="2"><code>allegro_hand</code></td><td>URDF</td><td>SimLab</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/allegro_hand/LICENSE">BSD-style</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td>MJCF (right)</td><td><a href="https://github.com/facebookresearch/spider">SPIDER</a>'s, on no base joints</td><td><a href="https://huggingface.co/datasets/retarget/retarget_full">Apache-2.0</a></td><td>—</td><td>—</td></tr>
<tr><td><code>arx_x5_gripper</code></td><td>URDF</td><td><a href="https://github.com/yuechen0614/RoboDojo">RoboDojo</a></td><td>MIT</td><td>YAML</td><td>✓</td></tr>
<tr><td><code>barrett_hand</code></td><td>URDF</td><td>Barrett Technology</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/barrett_hand/LICENSE">BSD-style</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>dclaw_gripper</code></td><td>URDF</td><td>ROBEL</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/dclaw_gripper/LICENSE">Apache-2.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td rowspan="2"><code>inspire_hand</code></td><td>URDF</td><td>Inspire Robots</td><td><a href="https://github.com/dexsuite/dex-urdf#robot-source">CC-BY-NC-SA-4.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td>MJCF (right)</td><td><a href="https://github.com/facebookresearch/spider">SPIDER</a>'s, on no base joints</td><td><a href="https://huggingface.co/datasets/retarget/retarget_full">Apache-2.0</a></td><td>—</td><td>—</td></tr>
<tr><td><code>leap_hand</code></td><td>URDF</td><td>Ananye Agarwal</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/leap_hand/LICENSE.txt">MIT</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td><code>mano_hand</code></td><td>URDF (right)</td><td><a href="https://mano.is.tue.mpg.de/">MANO</a></td><td><a href="https://mano.is.tue.mpg.de/license.html">MANO</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td><code>orcahand</code></td><td>URDF (right)</td><td><a href="https://github.com/orcahand/orcahand_description">ORCA</a></td><td><a href="https://github.com/orcahand/orcahand_description#license">MIT</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td><code>paxini_hand</code></td><td>URDF</td><td><a href="https://paxini.com/robot/dex/gen2">PaXini</a></td><td>—</td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td><code>robotiq_2f85</code></td><td>URDF</td><td><a href="https://github.com/a-price/robotiq_arg85_description">a-price</a></td><td><a href="https://github.com/a-price/robotiq_arg85_description/blob/master/package.xml">BSD</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>schunk_hand</code></td><td>URDF</td><td><a href="https://github.com/SCHUNK-SE-Co-KG/schunk_svh_ros_driver">SCHUNK</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/schunk_hand/LICENSE">GPLv3</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td rowspan="2"><code>shadow_hand</code></td><td>URDF</td><td><a href="https://github.com/shadow-robot/sr_common">Shadow Robot</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/shadow_hand/shadow_hand_right.urdf">BSD-3-Clause</a> + <a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/shadow_hand/LICENSE">Apache-2.0</a></td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td>MJCF (right)</td><td><a href="https://github.com/google-deepmind/mujoco_menagerie">Menagerie</a> / <a href="https://github.com/PKU-EPIC/DexGraspNet/blob/main/grasp_generation/mjcf/shadow_hand_wrist_free.xml">DexGraspNet</a></td><td><a href="https://github.com/google-deepmind/mujoco_menagerie/blob/main/shadow_hand/LICENSE">Apache-2.0</a> + <a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_description/end_effectors/shadow_hand_mjcf/LICENSE-CC-BY-NC-4.0.txt">CC-BY-NC-4.0</a></td><td>YAML (right)</td><td>—</td></tr>
<tr><td><code>sharpa_hand</code></td><td>URDF</td><td><a href="https://github.com/sharpa-robotics/sharpa-urdf-usd-xml">Sharpa Robotics</a></td><td><a href="https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/blob/main/LICENSE.txt">Apache-2.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>umi_gripper</code></td><td>MJCF</td><td><a href="https://github.com/google-deepmind/mujoco_menagerie">Menagerie</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/robots/robot_mj_description/end_effectors/umi_gripper/LICENSE">MIT</a></td><td>—</td><td>—</td></tr>
<tr><td rowspan="2"><code>xhand</code></td><td>URDF</td><td><a href="https://www.robotera.com/en/">RobotEra</a></td><td>—</td><td>YAML (right)</td><td>✓ (right)</td></tr>
<tr><td>MJCF (right)</td><td><a href="https://www.robotera.com/en/">RobotEra</a></td><td>—</td><td>—</td><td>✓</td></tr>
<tr><td rowspan="2"><code>wuji_hand</code> (Hand 1)</td><td>URDF</td><td><a href="https://github.com/wuji-technology/wuji-description">Wuji Technology</a></td><td><a href="https://github.com/wuji-technology/wuji-description/blob/main/LICENSE">MIT</a></td><td>YAML</td><td>✓</td></tr>
<tr><td>MJCF</td><td><a href="https://github.com/wuji-technology/wuji-description">Wuji Technology</a></td><td><a href="https://github.com/wuji-technology/wuji-description/blob/main/LICENSE">MIT</a></td><td>—</td><td>—</td></tr>
<tr><td rowspan="2"><code>wuji_hand_2_2</code> (Hand 2.2)</td><td>URDF</td><td><a href="https://github.com/wuji-technology/wuji-description">Wuji Technology</a></td><td><a href="https://github.com/wuji-technology/wuji-description/blob/main/LICENSE">MIT</a></td><td>YAML</td><td>✓</td></tr>
<tr><td>MJCF</td><td><a href="https://github.com/wuji-technology/wuji-description">Wuji Technology</a></td><td><a href="https://github.com/wuji-technology/wuji-description/blob/main/LICENSE">MIT</a></td><td>—</td><td>—</td></tr>
<tr><td rowspan="2"><code>yam_gripper</code></td><td>URDF</td><td><a href="https://github.com/i2rt-robotics/i2rt">I2RT</a></td><td><a href="https://github.com/i2rt-robotics/i2rt/blob/main/LICENSE">MIT</a></td><td>YAML</td><td>✓</td></tr>
<tr><td>MJCF</td><td><a href="https://github.com/i2rt-robotics/i2rt">I2RT</a></td><td><a href="https://github.com/i2rt-robotics/i2rt/blob/main/LICENSE">MIT</a></td><td>—</td><td>✓</td></tr>
</tbody>
</table>

### Humanoids

<table>
<thead>
<tr><th>Name</th><th>Format</th><th>Source</th><th>License</th><th>Collision spheres</th><th>Self-collision ignore</th></tr>
</thead>
<tbody>
<tr><td><code>agibot_a3</code></td><td>URDF</td><td><a href="https://github.com/AgibotTech/A3-A3U-robot-model/tree/4a7d69bd/a3_t3d0">AgiBot</a></td><td><a href="https://github.com/AgibotTech/A3-A3U-robot-model/blob/4a7d69bd/LICENSE.txt">Mulan PSL v2</a></td><td>—</td><td>—</td></tr>
<tr><td><code>agibot_x2</code></td><td>URDF</td><td><a href="https://github.com/AgibotTech/agibot_x2_urdf/tree/77f43eb0/X2_URDF-v1.4.0">AgiBot</a></td><td><a href="https://github.com/AgibotTech/agibot_x2_urdf/blob/77f43eb0/LICENSE">Mulan PSL v2</a></td><td>—</td><td>—</td></tr>
<tr><td><code>apptronik_apollo</code></td><td>MJCF</td><td><a href="https://github.com/google-deepmind/mujoco_menagerie/tree/71f066ad/apptronik_apollo">Menagerie</a></td><td><a href="https://github.com/google-deepmind/mujoco_menagerie/blob/71f066ad/apptronik_apollo/LICENSE">Apache-2.0</a></td><td>—</td><td>—</td></tr>
<tr><td><code>berkeley_humanoid_lite</code></td><td>URDF</td><td><a href="https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets">Hybrid Robotics</a></td><td><a href="https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets/blob/main/LICENCE">CC-BY-SA-4.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>booster_k1</code></td><td>URDF</td><td><a href="https://github.com/BoosterRobotics/booster_assets/tree/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/robots/K1">Booster</a></td><td><a href="https://github.com/BoosterRobotics/booster_assets/blob/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>booster_t1</code></td><td>URDF</td><td><a href="https://github.com/BoosterRobotics/booster_assets/tree/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/robots/T1">Booster</a></td><td><a href="https://github.com/BoosterRobotics/booster_assets/blob/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>booster_t2</code></td><td>URDF</td><td><a href="https://github.com/BoosterRobotics/booster_assets/tree/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/robots/T2/T2_31dof">Booster</a></td><td><a href="https://github.com/BoosterRobotics/booster_assets/blob/3c2dfa99e09beddf092e0d6521dbbcec7e7903ed/LICENSE">BSD-3-Clause</a></td><td>—</td><td>—</td></tr>
<tr><td><code>engineai_pm01</code></td><td>URDF</td><td><a href="https://github.com/engineai-robotics/engineai_amp/tree/83ba64bb/source/engineai_lab/assets/pm01">EngineAI</a></td><td><a href="https://github.com/engineai-robotics/engineai_amp/blob/83ba64bb/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>fourier_gr3</code></td><td>URDF</td><td><a href="https://github.com/FFTAI/Wiki-GRx-Models/blob/master/GRX/GR3/gr3v2_1_1/basic_urdf/gr3v2_1_1_dummy_hand.urdf">Fourier</a></td><td><a href="https://github.com/FFTAI/Wiki-GRx-Models/blob/master/LICENSE">GPLv3</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>fourier_n1</code></td><td>URDF</td><td><a href="https://github.com/FFTAI/Wiki-GRx-MJCF/tree/3079af89/models/N1">Fourier</a></td><td><a href="https://github.com/FFTAI/Wiki-GRx-MJCF/blob/3079af89/LICENSE">Apache-2.0</a></td><td>—</td><td>—</td></tr>
<tr><td><code>hightorque_hi</code></td><td>URDF</td><td><a href="https://github.com/HighTorque-Robotics/HT_Robot_URDF/tree/5675b9aa/hi_25dof">HighTorque</a> (fetched from GitHub)</td><td>— (no license file; not re-hosted)</td><td>—</td><td>—</td></tr>
<tr><td><code>kuavo_s45</code></td><td>MJCF</td><td><a href="https://github.com/LejuRobotics/kuavo-ros-opensource/tree/fb3ab15f/src/kuavo_assets/models/biped_s45">Leju</a></td><td><a href="https://github.com/LejuRobotics/kuavo-ros-opensource/blob/fb3ab15f/LICENSE">MIT</a></td><td>—</td><td>—</td></tr>
<tr><td><code>pal_talos</code></td><td>URDF</td><td><a href="https://github.com/stack-of-tasks/talos-data/blob/dc636c94/urdf/talos_reduced_v2.urdf">PAL Robotics / Stack of Tasks</a></td><td><a href="https://github.com/stack-of-tasks/talos-data/blob/dc636c94/LICENSE">LGPL-3.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>pnd_adam_lite</code></td><td>URDF</td><td><a href="https://github.com/pndbotics/pnd_models/tree/38420a65/adam_lite">PNDbotics</a></td><td><a href="https://github.com/pndbotics/pnd_models/blob/38420a65/adam_license.txt">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>tienkung2_lite</code></td><td>URDF</td><td><a href="https://github.com/Open-X-Humanoid/TienKung-Lab/tree/e09a70b6/legged_lab/assets/tienkung2_lite">X-Humanoid</a></td><td><a href="https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6/LICENSE">BSD-3-Clause</a></td><td>—</td><td>—</td></tr>
<tr><td><code>tienkung_lite</code></td><td>URDF</td><td><a href="https://github.com/Open-X-Humanoid/TienKung_URDF/tree/4c2c061d/lite_urdf_publish">X-Humanoid</a></td><td><a href="https://github.com/Open-X-Humanoid/TienKung_URDF/blob/4c2c061d/licence">OpenAtom Open Hardware 1.0</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>toddlerbot_2xc</code></td><td>URDF</td><td><a href="https://github.com/hshi74/toddlerbot/tree/e337f3b1/toddlerbot/descriptions/toddlerbot_2xc">ToddlerBot</a></td><td><a href="https://github.com/hshi74/toddlerbot/blob/e337f3b1/LICENSE">MIT</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>unitree_g1</code></td><td>URDF</td><td><a href="https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description">Unitree</a></td><td><a href="https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>unitree_h1</code></td><td>URDF</td><td><a href="https://github.com/unitreerobotics/unitree_ros/tree/ccfc6fd8/robots/h1_description">Unitree</a></td><td><a href="https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>unitree_h1_2</code></td><td>URDF</td><td><a href="https://github.com/unitreerobotics/unitree_ros/blob/master/robots/h1_2_description/h1_2_handless.urdf">Unitree</a></td><td><a href="https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE">BSD-3-Clause</a></td><td>YAML</td><td>✓</td></tr>
<tr><td><code>unitree_h2</code></td><td>URDF</td><td><a href="https://github.com/unitreerobotics/unitree_ros/tree/8ab33595/robots/h2_description">Unitree</a></td><td><a href="https://github.com/unitreerobotics/unitree_ros/blob/8ab33595/LICENSE">BSD-3-Clause</a></td><td>—</td><td>—</td></tr>
</tbody>
</table>

## Datasets

Releases whose licenses allow it are kept as released, in zip shards, in
[`openrobokit/retargeting`](https://huggingface.co/datasets/openrobokit/retargeting)'s `source/<dataset>/`; each dataset's module
(`robokit.assets.datasets.<name>`) reads the files it needs. The others come from their own sites.

<table>
<thead>
<tr><th>Name</th><th>Format</th><th>Source</th><th>License</th></tr>
</thead>
<tbody>
<tr><td><code>aistpp</code></td><td>ZIP (PKL)</td><td><a href="https://google.github.io/aistplusplus_dataset/">AIST++</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/c553d83502da0d7decebaa96cfaa5e13c060dd57/datasets/aistpp/NOTICE.md">CC-BY-4.0</a></td></tr>
<tr><td><code>amass</code></td><td>NPZ</td><td><a href="https://amass.is.tue.mpg.de/">AMASS</a> SMPL+H G (a local copy, the <a href="https://huggingface.co/datasets/realdream-ai/AMASS">realdream-ai/AMASS</a> mirror, or MPI; not in our HF repo)</td><td><a href="https://amass.is.tue.mpg.de/license.html">AMASS</a></td></tr>
<tr><td><code>arctic</code></td><td>NPY</td><td><a href="https://arctic.is.tue.mpg.de/">ARCTIC</a> <code>raw_seqs</code> and <code>meta</code> (a third party's gated HF copy, <a href="https://huggingface.co/datasets/play0718/egoCDT">play0718/egoCDT</a>, MPI's zips byte for byte, if it granted you access; else MPI, with <code>ARCTIC_USERNAME</code>/<code>ARCTIC_PASSWORD</code>)</td><td><a href="https://arctic.is.tue.mpg.de/license.html">ARCTIC</a></td></tr>
<tr><td><code>behave</code></td><td>NPZ, OBJ</td><td><a href="https://virtualhumans.mpi-inf.mpg.de/behave/">BEHAVE</a> 30 fps SMPL-H and object fits, object meshes (MPI-INF's links, no login; not in our HF repo)</td><td><a href="https://virtualhumans.mpi-inf.mpg.de/behave/license.html">BEHAVE</a></td></tr>
<tr><td><code>bones_seed</code></td><td>BVH, Parquet</td><td><a href="https://bones.studio/datasets/seed">BONES-SEED</a> metadata and SOMA BVHs (<code>bvh_dir()</code>: its first 100 unmirrored uniform-body clips), streamed from its gated HF repo (<a href="https://huggingface.co/datasets/bones-studio/seed">bones-studio/seed</a>; not in our HF repo)</td><td><a href="https://bones.studio/info/seed-license">BONES-SEED</a></td></tr>
<tr><td><code>chairs</code></td><td>NPY, OBJ</td><td><a href="https://github.com/jnnan/chairs">CHAIRS</a> annotations and part meshes (the Drive link its form sends, in <code>CHAIRS_URL</code>; not in our HF repo)</td><td><a href="https://forms.gle/t4SjmJS4RPx7AFvFA">CHAIRS (research only, no sharing)</a></td></tr>
<tr><td><code>climb</code></td><td>NPY, OBJ</td><td>OmniRetarget / <a href="https://github.com/amazon-far/holosoma/tree/bccd4d7451640a2800ddc77e469d911a84f91994/src/holosoma_retargeting/holosoma_retargeting/demo_data/climb/mocap_climb_seq_0">Holosoma</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td><a href="https://github.com/amazon-far/holosoma/blob/bccd4d7451640a2800ddc77e469d911a84f91994/LICENSE">Apache-2.0</a></td></tr>
<tr><td><code>core4d</code></td><td>NPZ, NPY, JSON, OBJ</td><td><a href="https://core4d.github.io/">CORE4D</a>-Real human-object motions (v1), cameras and objects, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a> (<code>core4d.release_dir()</code>; <code>split="real_v2"</code>: v2 motions; <code>split="synthetic"</code>: CORE4D-Synthetic)</td><td><a href="https://github.com/leolyliu/CORE4D-Instructions">CC-BY-4.0</a></td></tr>
<tr><td><code>couch</code></td><td>NPZ, PLY, PKL</td><td><a href="https://virtualhumans.mpi-inf.mpg.de/couch/">COUCH</a> SMPL-H mocap with chair poses, chair meshes and body shapes (MPI-INF's links, no login; not in our HF repo)</td><td><a href="https://virtualhumans.mpi-inf.mpg.de/couch/license.html">COUCH</a></td></tr>
<tr><td><code>dex_retargeting</code></td><td>PKL</td><td><a href="https://github.com/dexsuite/dex-retargeting">dex-retargeting</a> / <a href="https://dex-ycb.github.io/">DexYCB</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/datasets/dex_retargeting/LICENSE-CC-BY-NC-4.0.txt">CC-BY-NC-4.0</a></td></tr>
<tr><td><code>dexgraspnet</code></td><td>OBJ, NPY, JSON</td><td><a href="https://pku-epic.github.io/DexGraspNet/">DexGraspNet</a> DGN_2k objects and scenes as <a href="https://github.com/JYChen18/BODex">BODex</a> processed them (<a href="https://huggingface.co/datasets/JiayiChenPKU/BODex">JiayiChenPKU/BODex</a>; not in our HF repo)</td><td><a href="https://huggingface.co/datasets/JiayiChenPKU/BODex">CC-BY-NC-4.0</a></td></tr>
<tr><td><code>dexcanvas</code></td><td>Parquet, URDF, STL</td><td><a href="https://dexcanvas.github.io/">DexCanvas</a> trajectories (MANO, object poses, contacts), hand URDFs and object meshes, from its HF repo (<a href="https://huggingface.co/datasets/Dex-GEM/DexCanvas">Dex-GEM/DexCanvas</a>; not its images)</td><td><a href="https://huggingface.co/datasets/Dex-GEM/DexCanvas/blob/main/LICENSE">ODbL</a></td></tr>
<tr><td><code>dexmachina</code></td><td>NPZ</td><td><a href="https://project-dexmachina.github.io/">DexMachina</a> / <a href="https://arctic.is.tue.mpg.de/">ARCTIC</a></td><td><a href="https://arctic.is.tue.mpg.de/license.html">ARCTIC</a></td></tr>
<tr><td><code>dexterhand</code></td><td>NPZ</td><td><a href="https://pku-mocca.github.io/Dextercap-Page/">DexterHand</a> (DexterCap) 60 fps left-hand MANO and object poses of 7 sessions, objects built from their class and size, from its HF repo (<a href="https://huggingface.co/datasets/pku-mocca/DexterHand">pku-mocca/DexterHand</a>; not in our HF repo)</td><td><a href="https://huggingface.co/datasets/pku-mocca/DexterHand">Apache-2.0</a></td></tr>
<tr><td><code>dexycb</code></td><td>NPZ, JSON, OBJ</td><td><a href="https://dex-ycb.github.io/">DexYCB</a> (its sequences' <code>meta.yml</code> and <code>pose.npz</code>, models and calibration also in <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>: <code>dexycb.release_dir()</code>)</td><td><a href="https://dex-ycb.github.io/#license">CC-BY-NC-4.0</a></td></tr>
<tr><td><code>gigahands</code></td><td>NPZ</td><td><a href="https://github.com/brown-ivl/gigahands">GigaHands</a> (<code>hand_poses</code>, objects: <a href="https://huggingface.co/datasets/freddie007/GigaHands">its release</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td><a href="https://github.com/brown-ivl/gigahands#license">CC-BY-NC-4.0</a></td></tr>
<tr><td><code>grab</code></td><td>NPZ, PLY</td><td><a href="https://grab.is.tue.mpg.de/">GRAB</a> sequences, subject hand and object meshes (a third party's HF copy, <a href="https://huggingface.co/datasets/liujiting/grab">liujiting/grab</a>, its files checked against MPI's; else MPI, with <code>GRAB_USERNAME</code>/<code>GRAB_PASSWORD</code>)</td><td><a href="https://grab.is.tue.mpg.de/license.html">GRAB</a></td></tr>
<tr><td><code>handx</code></td><td>NPZ, JSON</td><td><a href="https://github.com/handx-project/HandX">HandX</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a> (<code>handx.release_dir()</code>)</td><td><a href="https://huggingface.co/datasets/alexzhang598/HandX/blob/main/LICENSE">Snap Non-Commercial Research</a></td></tr>
<tr><td><code>h2o</code></td><td>TXT, OBJ</td><td><a href="https://h2odataset.ethz.ch/">H2O</a> pose release (<a href="https://doi.org/10.3929/ethz-b-000685070">doi:10.3929/ethz-b-000685070</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td>CC-BY-NC-4.0</td></tr>
<tr><td><code>himo</code></td><td>NPZ, NPY, OBJ, TXT</td><td><a href="https://github.com/LvXinTao/HIMO_dataset">HIMO</a> SMPL-X fits, object poses and meshes, texts (the Drive folder its form sends, in HIMO_URL; not in our HF repo)</td><td><a href="https://github.com/LvXinTao/HIMO_dataset/blob/main/LICENSE">HIMO (non-commercial, no distribution)</a></td></tr>
<tr><td><code>hiphi</code></td><td>BVH, CSV, OBJ</td><td><a href="https://noitom-robotics.github.io/hiphi/">HiPHI</a> motions, object tracks and meshes, from its gated HF repo (<a href="https://huggingface.co/datasets/noitomrobotics/HiPHI">noitomrobotics/HiPHI</a>; not in our HF repo)</td><td><a href="https://modalitynet.com/Open-Research-License">ModalityNet Open Research</a></td></tr>
<tr><td><code>hodome</code></td><td>NPZ, JSON, OBJ</td><td><a href="https://juzezhang.github.io/NeuralDome/">NeuralDome / HODome</a> body fits, object poses and scans, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a> (<code>hodome.release_dir()</code>)</td><td>CC-BY-NC-4.0</td></tr>
<tr><td><code>ho3d</code></td><td>PKL</td><td><a href="https://github.com/shreyashampali/ho3d">HO-3D v3</a> train annotations (its zip, read by range: a third party's HF copy, <a href="https://huggingface.co/datasets/jhoonjwa/ho3d_full">jhoonjwa/ho3d_full</a>, the same bytes; else its OneDrive)</td><td><a href="https://github.com/shreyashampali/ho3d">HO-3D (academic, no redistribution)</a></td></tr>
<tr><td><code>hocap</code></td><td>NPY, YAML, OBJ</td><td><a href="https://irvlutd.github.io/HOCap/">HO-Cap</a> poses, calibration and object meshes (from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td>CC-BY-4.0</td></tr>
<tr><td><code>hograspnet</code></td><td>JSON, OBJ</td><td><a href="https://github.com/UVR-WJCHO/HOGraspNet">HOGraspNet</a> annotations and object scans (the <code>urls.zip</code> link its form sends, in <code>HOGRASPNET_URLS</code>; <code>hograspnet.data_dir(subjects)</code>)</td><td><a href="https://github.com/UVR-WJCHO/HOGraspNet#terms">HOGraspNet (academic, no redistribution)</a></td></tr>
<tr><td><code>hoi4d</code></td><td>PKL</td><td><a href="https://hoi4d.github.io/">HOI4D</a> right-hand poses, object poses and CAD models (from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td>CC-BY-NC-4.0</td></tr>
<tr><td><code>hoi_m3</code></td><td>NPZ, JSON, OBJ</td><td><a href="https://github.com/Juzezhang/HOIM3_Toolbox">HOI-M³</a> V2 SMPL-X fits, object poses and meshes, from <a href="https://drive.google.com/drive/folders/1pXUHX0Y9Q6IVKNxjzz7iuRoFPCGociOF">its Drive folder</a> (not in our HF repo)</td><td>none given</td></tr>
<tr><td><code>hot3d</code></td><td>JSON, GLB</td><td><a href="https://huggingface.co/datasets/bop-benchmark/hot3d">HOT3D-Clips</a> (each clip's JSONs and its <code>object_models_eval</code>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td><a href="https://projectaria.com/datasets/hot3D/license">CC-BY-NC-SA-4.0 (hands)</a></td></tr>
<tr><td><code>hrdexdb</code></td><td>JSON, NPY, NPZ, OBJ</td><td><a href="https://huggingface.co/datasets/HRDexDB/HRDexDB">HRDexDB</a> human episodes: hand fits, calibrations, object tracks and meshes, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td>CC-BY-NC-4.0</td></tr>
<tr><td><code>humoto</code></td><td>FBX, GLB</td><td><a href="https://github.com/adobe-research/humoto">HUMOTO</a> public subset, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a> (<code>humoto.release_dir()</code>)</td><td><a href="https://github.com/adobe-research/humoto">Adobe Research License</a></td></tr>
<tr><td><code>imhd</code></td><td>PKL, OBJ</td><td><a href="https://github.com/AfterJourney00/IMHD-Dataset">IMHD²</a> SMPL-H and object fits and object meshes, from its HF repo (<a href="https://huggingface.co/datasets/AfterJourney/IMHD-Dataset">AfterJourney/IMHD-Dataset</a>)</td><td><a href="https://github.com/AfterJourney00/IMHD-Dataset/blob/main/LICENSE">IMHD² (non-commercial, no redistribution)</a>; its HF card says CC-BY-NC-SA-4.0</td></tr>
<tr><td><code>interact</code></td><td>NPZ, OBJ, CSV</td><td><a href="https://github.com/wzyabcas/InterAct">InterAct</a>'s processed NeuralDome, IMHD², CHAIRS and OMOMO with texts (the zip its form linked on 2026-12-05, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>: interact.release_dir())</td><td><a href="https://github.com/wzyabcas/InterAct/blob/ee40b67aca8cf5f5ceb07c7e200df2694b8add1c/InterAct_license.pdf">CC-BY-NC-SA-4.0</a> (annotations; each sub-dataset its own)</td></tr>
<tr><td><code>intercap</code></td><td>PKL, PLY</td><td><a href="https://intercap.is.tue.mpg.de/">InterCap</a> SMPL-X and object fits (<code>res_2.pkl</code>, read by range from MPI with <code>INTERCAP_USERNAME</code>/<code>INTERCAP_PASSWORD</code>) and <a href="https://github.com/YinghaoHuang91/InterCap">its GitHub</a>'s object meshes</td><td><a href="https://intercap.is.tue.mpg.de/license.html">InterCap</a></td></tr>
<tr><td><code>lafan1</code></td><td>BVH; G1 CSV</td><td><a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">Ubisoft La Forge</a> (its zip, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>); its G1 retargeting from <a href="https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset">lvhaidong/LAFAN1_Retargeting_Dataset</a></td><td><a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt">CC-BY-NC-ND-4.0</a></td></tr>
<tr><td><code>nist_assembly</code></td><td>XML, NPZ</td><td><a href="https://github.com/suniique/assembly-nist">AssembleNIST</a> / <a href="https://github.com/UW-Lab/UWLab">UW Lab</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/7f93a3a7ad57d6bde5b5fc47bbfad02c027db387/datasets/nist_assembly/NOTICE.md">MIT</a></td></tr>
<tr><td><code>oakink</code></td><td>PKL</td><td><a href="https://oakink.net/">OakInk</a> OakInk-Image annotations (camera 0's <code>general_info</code>) and object meshes (<a href="https://huggingface.co/datasets/oakink/OakInk-v1">OakInk-v1</a>'s <code>image/obj.zip</code>), from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td>CC-BY-NC-SA-3.0</td></tr>
<tr><td><code>oakink2</code></td><td>NPZ</td><td><a href="https://huggingface.co/datasets/kelvin34501/OakInk-v2">OakInk-v2</a> (<code>anno_preview</code>, <code>object_raw</code>: from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/datasets/oakink2/LICENSE-CC-BY-SA-4.0.txt">CC-BY-SA-4.0</a></td></tr>
<tr><td><code>omomo</code></td><td>PT, PKL, OBJ</td><td><a href="https://lijiaman.github.io/projects/omomo/">OMOMO</a> (<code>release/</code>: <a href="https://github.com/lijiaman/omomo_release">its release</a>) / <a href="https://sirui-xu.github.io/InterMimic/">InterMimic</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/6c7d94e4ace25a1ec674cce237ef90ff9c159f22/datasets/omomo/NOTICE.md">—</a></td></tr>
<tr><td><code>parahome</code></td><td>PKL, JSON, OBJ</td><td><a href="https://github.com/snuvclab/ParaHome">ParaHome</a> (<code>seq_dir</code>, <code>scan_dir</code>: the release's <code>seq.zip</code> and <code>scan.zip</code>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>)</td><td><a href="https://github.com/snuvclab/ParaHome#license">CC-BY-NC-SA-4.0</a></td></tr>
<tr><td><code>robometrics</code></td><td>YAML</td><td><a href="https://github.com/fishbotics/robometrics">robometrics</a>' MotionBenchMaker and MPiNets Panda planning problems, read from its package (<code>robometrics.load_problems()</code>; not in our HF repo)</td><td><a href="https://github.com/fishbotics/robometrics/blob/main/LICENSE">MIT</a></td></tr>
<tr><td><code>robomocap</code></td><td>NPZ, CSV</td><td><a href="https://bitrobot-foundation.github.io/robomocap/">RoboMoCap</a>'s 5,760 sessions: each one's SMPL-X fit (<code>motions/smplx.npz</code>, 120 Hz), fetched on demand from its HF repo (<a href="https://huggingface.co/datasets/BitRobot/robomocap">BitRobot/robomocap</a>; not in our HF repo)</td><td><a href="https://creativecommons.org/licenses/by/4.0/">CC-BY-4.0</a></td></tr>
<tr><td><code>spider</code></td><td>XML, NPZ, YAML, OBJ</td><td><a href="https://github.com/facebookresearch/spider">SPIDER</a>'s retargeted clips of DexYCB, HOT3D, HRDexDB and OakInk on four hands, streamed from its HF repo (<a href="https://huggingface.co/datasets/retarget/retarget_full">retarget/retarget_full</a>)</td><td><a href="https://huggingface.co/datasets/retarget/retarget_full">Apache-2.0</a></td></tr>
<tr><td><code>taco</code></td><td>PKL</td><td><a href="https://taco2024.github.io/">TACO</a> <code>Hand_Poses.zip</code>, <code>Object_Poses.zip</code>, <code>Object_Models.zip</code> (<a href="https://huggingface.co/datasets/leolyliu/TACO">leolyliu/TACO</a>'s, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>, read by range)</td><td><a href="https://github.com/Satorinal/TACO#license">CC-BY-4.0</a></td></tr>
<tr><td><code>trumans</code></td><td>NPY, PKL, OBJ, TXT</td><td><a href="https://github.com/jnnan/trumans_utils">TRUMANS</a> SMPL-X motions, object poses and meshes, scenes, actions (its Drive folder on 2026-12-05, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a>: trumans.release_dir(); no Blender files, renders or videos)</td><td><a href="https://docs.google.com/forms/d/e/1FAIpQLSdF62BQ9TQTSTW0HzyNeRPhlzmREL5T8hUGn-484W1I3eVihQ/viewform">TRUMANS terms</a> (non-commercial)</td></tr>
<tr><td><code>style100</code></td><td>ZIP (BVH)</td><td><a href="https://www.ianxmason.com/100style/">100STYLE</a>, from <a href="https://huggingface.co/datasets/openrobokit/retargeting">openrobokit/retargeting</a></td><td><a href="https://huggingface.co/datasets/openrobokit/robokit/blob/c553d83502da0d7decebaa96cfaa5e13c060dd57/datasets/100style/NOTICE.md">CC-BY-4.0</a></td></tr>
</tbody>
</table>

Some licenses forbid hosting a copy:

- ARCTIC, GRAB, AMASS and HO-3D (above): from third parties' HF copies first, checked against the releases but not ours.
  ARCTIC's copy is gated: ask it for access. Else from MPI, with your login, or HO-3D's OneDrive.
- BONES-SEED and HiPHI (above): gated on Hugging Face; accept their terms, then `hf auth login`
  (`bones_seed.bvh_dir()` then streams BONES-SEED's first clips).
- BEHAVE, COUCH, InterCap, HOGraspNet, CHAIRS and HIMO (above): from their own sites. InterCap needs your MPI login.
  HOGraspNet, CHAIRS and HIMO need the links their forms send you, kept out of the code as their terms ask.
- HOI-M³ (above) has no license: from its Drive folder, a file at a time (Drive's quota stopped a copy of the whole).

Not here: [HOH](https://hohdataset.github.io/) gives its data by email; no module can reach it first.

## User-provided body models

Download [MANO](https://mano.is.tue.mpg.de/), [SMPL-X](https://smpl-x.is.tue.mpg.de/) or SMPL+H (the MANO site's
Extended SMPL+H model, `smplh.tar.xz`) from its official website after accepting its license. Put the files you need
under `~/.robokit/body_models/`, or set `ROBOKIT_BODY_MODELS` to another folder:

- `mano/MANO_RIGHT.pkl` or `mano/MANO_LEFT.pkl`
- `smplx/SMPLX_NEUTRAL.npz`, `smplx/SMPLX_MALE.npz`, or `smplx/SMPLX_FEMALE.npz`
- `smplh/SMPLH_NEUTRAL.npz`, `smplh/SMPLH_MALE.npz`, or `smplh/SMPLH_FEMALE.npz`: the archive's `<gender>/model.npz`

```python
# docs: hide
# xdoctest: +REQUIRES(env:ROBOKIT_BODY_MODELS)
# docs: endhide
from robokit.smplx import load_mano, load_smplx

hand = load_mano()  # or load_mano("/path/to/MANO_RIGHT.pkl")
body = load_smplx()  # load_smplh(gender="male") loads SMPL+H
# docs: hide
assert hand is not None and body is not None
# docs: endhide
```

NPZs load directly. PKLs convert once beside the originals, so the folder must be writable.
RoboKit never downloads body models.
