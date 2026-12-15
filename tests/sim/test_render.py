"""`RenderConfig`: a pose camera draws as the MJCF camera there; ovrtx poses every world's bodies as MuJoCo does."""

import importlib.util
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import warp as wp


mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
from robokit.sim import RenderConfig, Sim, build_sim  # noqa: E402


# a ball, a box, and a link on a hinge under a static body: a name the USD encodes ("arm/base") and an unnamed body
XML = """
<mujoco>
  <worldbody>
    <camera name="view" pos="0.9 -0.9 0.8" xyaxes="1 1 0 -0.4 0.4 0.8" fovy="50"/>
    <body name="ball" pos="0.15 0.1 0.1"><freejoint/><geom size="0.08" rgba="0.9 0.1 0.1 1"/></body>
    <body pos="-0.2 0.2 0.07"><freejoint/><geom type="box" size="0.07 0.05 0.07" rgba="0.1 0.8 0.1 1"/></body>
    <body name="arm/base" pos="0 -0.25 0.05">
      <geom type="cylinder" size="0.05 0.05"/>
      <body name="arm/link" pos="0 0 0.05">
        <joint name="hinge" axis="1 0 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.25" size="0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _sim(nworld: int) -> "Sim":
    """The scene's worlds, each with its own poses."""
    model = mujoco.MjModel.from_xml_string(XML)
    sim = build_sim(model, "mjwarp", nworld)
    rng = np.random.default_rng(0)
    qpos = np.tile(model.qpos0, (nworld, 1))
    qpos[:, [0, 1, 7, 8]] += rng.uniform(-0.1, 0.1, (nworld, 4))
    quat = rng.normal(size=(nworld, 4))
    qpos[:, 10:14] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    qpos[:, 14] = rng.uniform(-1.2, 1.2, nworld)
    sim.data.qpos.assign(qpos)
    sim.forward()
    return sim


class TestSegmentation:
    def test_geom_pair_and_background(self):
        """A centered sphere reports its object ID and type, while a corner reports a miss."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><camera name="view" pos="0 0 1"/><geom name="sphere" size=".15"/></worldbody></mujoco>'
        )
        sim = build_sim(model, "mjwarp", 2, device="cpu")
        renderer = RenderConfig("view", (16, 16), segmentation=True).build(sim)
        renderer.render()
        tags = renderer.segmentation
        geom = [model.geom("sphere").id, int(mujoco.mjtObj.mjOBJ_GEOM)]
        assert tags[:, 8, 8].tolist() == [geom, geom]
        assert tags[:, 0, 0].tolist() == [[-1, -1], [-1, -1]]
        renderer.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="MuJoCo Warp's renderer builds its BVH on CUDA")
class TestRender:
    def test_pose_camera_matches_mjcf_camera(self):
        """A pose camera, its rays from a model of just that camera, draws what the MJCF camera there draws."""
        sim = _sim(3)
        mjm, cam = sim.mjm, sim.mjm.camera("view").id
        pose = np.concatenate([mjm.cam_pos[cam], mjm.cam_quat[cam]])
        views = [RenderConfig(camera, (48, 32), fovy=50.0, depth=True).build(sim) for camera in ("view", pose)]
        rgb = [view.render() for view in views]
        assert (rgb[0] != rgb[0][0, 0, 0]).any()  # not blank
        torch.testing.assert_close(rgb[1].int(), rgb[0].int(), atol=1, rtol=0)  # rays rounded alike to a level
        torch.testing.assert_close(views[1].depth, views[0].depth, atol=1e-4, rtol=0)

    @pytest.mark.regression("#638")
    def test_draws_the_state_after_a_step(self):
        """A step leaves the poses at its last substep's start: the picture is of `qpos` after it all the same."""
        sim = _sim(2)
        wp.to_torch(sim.data.qvel)[:, 0] = 5.0  # the ball 1 cm along x per substep
        view = RenderConfig("view", (64, 48), depth=True).build(sim)
        sim.step()
        view.render()
        after_step = view.depth.clone()
        sim.kinematics()
        view.render()
        torch.testing.assert_close(after_step, view.depth)

    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_poses_bodies_as_mujoco(self):
        """Each world's silhouette (nearer than 2 m) in ovrtx is MuJoCo Warp's, side by side too; unpictured: none."""
        sim = _sim(5)
        sim.set_torch_stream()
        depth = []
        for name, options in (("mujoco", {}), ("ovrtx", {}), ("ovrtx", {"pictured": 3, "spacing": 2.0})):
            view = RenderConfig("view", (64, 48), depth=True, options={name: options}).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou
        assert (depth[2][:3] == depth[1][:3]).float().mean() > 0.98
        assert not depth[2][3:].any()

    @pytest.mark.regression("#564")
    @pytest.mark.parametrize(("physics", "device", "worlds"), [("mjwarp", "cuda", 2), ("mujoco", "cpu", 1)])
    def test_env_render_overview(self, physics: str, device: str, worlds: int):
        """A classical-control task without a camera renders every world from an overview of the robot."""
        from robokit.env import Build, Env
        from robokit.tasks.classic_control import cartpole

        scene = Build(cartpole.build_scene, device=device)
        env = Env(replace(cartpole.SWINGUP, num_envs=worlds, scene=scene, physics=physics))
        env.reset(seed=0)
        rgb = env.render()
        assert rgb.shape == (worlds, 120, 160, 3)
        assert (rgb.float().std((1, 2, 3)) > 10).all()  # the cart and pole, not an empty view
        env.sim.data.torch.qpos[:, 0] = 0.4
        env.step(torch.zeros((worlds, 1), device=device))
        assert not torch.equal(env.render(), rgb)
        env.close()
        assert env._camera is None

    @pytest.mark.regression("#646")
    def test_cpu_camera_joins_state(self):
        """On the CPU backend a camera's pictures sit with the sim's data, so one observation group joins them."""
        from robokit import mdp
        from robokit.env import Build, Env, Observation
        from robokit.tasks.classic_control import cartpole

        policy = [*cartpole.SWINGUP.observations["policy"], Observation(mdp.rgb)]
        config = replace(cartpole.SWINGUP, num_envs=1, scene=Build(cartpole.build_scene, device="cpu"), physics="mujoco",
                         cameras={"camera": RenderConfig(size=(16, 12))}, observations={"policy": policy})  # fmt: skip
        env = Env(config)
        obs, _ = env.reset(seed=0)
        assert obs["policy"].device.type == "cpu"
        assert obs["policy"].shape[1] > 16 * 12 * 3
        env.close()

    @pytest.mark.regression("#639")
    def test_env_draws_a_camera_once_a_step(self):
        """The policy and the critic read one camera: `Env` draws it once a step, as a sensor."""
        from robokit.env import Env
        from robokit.tasks.gripper.panda_pick_cartesian import PANDA_PICK_CARTESIAN_RGB

        with wp.ScopedDevice("cpu"):
            env = Env(replace(PANDA_PICK_CARTESIAN_RGB, num_envs=2))
        env.reset(seed=0)
        view, draws = env.cameras["camera"].view, []
        render = view.render
        view.render = lambda: draws.append(1) or render()
        for step in (1, 2):
            obs = env.step(torch.zeros((2, len(env.action_names))))[0]
            assert len(draws) == step
            torch.testing.assert_close(obs["policy"], obs["critic"])
        env.close()

    @pytest.mark.regression("#567")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_draws_its_usd_scene(self):
        """A sim of a USD scene (`usd_scene.load`) drawn by ovrtx from that USD (`usd=`): MuJoCo Warp's silhouettes."""
        pytest.importorskip("newton")
        from robokit.sim import mjcf_scene, usd_scene

        usd = mjcf_scene.to_usd(mujoco.MjModel.from_xml_string(XML))
        sim = build_sim(usd_scene.load(usd), "mjwarp", 2)
        sim.set_torch_stream()
        depth = []
        for name, options in (("mujoco", {}), ("ovrtx", {"usd": usd})):
            pose = (0.9, -0.9, 0.8, 0.8205, 0.4247, 0.1759, 0.3399)
            view = RenderConfig(pose, (64, 48), fovy=50.0, depth=True, options={name: options}).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou

    @pytest.mark.regression("#568")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_draws_each_worlds_sizes(self):
        """Worlds of scenes that differ in a ball's radius (a sim of two specs): ovrtx draws each world's ball."""
        specs = [mujoco.MjSpec.from_string(XML.replace('size="0.08"', f'size="{r}"')) for r in (0.08, 0.16)]
        sim = build_sim(specs, "mjwarp", [1, 1])
        sim.set_torch_stream()
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("view", (64, 48), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou

    @pytest.mark.regression("#569")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_poses_world_geoms(self):
        """A world geom a task moves per world (a task's targets, `data.geom_xpos`): where MuJoCo Warp draws it."""
        xml = XML.replace("<worldbody>", '<worldbody><geom name="target" pos="0.3 -0.3 0.1" size="0.06"/>')
        sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2)
        sim.set_torch_stream()
        wp.to_torch(sim.data.geom_xpos)[1, 0] = torch.tensor([-0.3, 0.3, 0.2])  # world 1's target elsewhere
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("view", (64, 48), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou

    @pytest.mark.regression("#572")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_shows_planes_from_the_front(self):
        """A wall plane facing away from the camera: MuJoCo doesn't draw it, nor does ovrtx; one facing it, both do."""
        walls = '<geom type="plane" size="0.3 0.3 0.01" pos="-0.4 0 0.3" zaxis="-1 0 0"/>'
        walls += '<geom type="plane" size="0.3 0.3 0.01" pos="0 0.4 0.3" zaxis="0 -1 0"/>'
        sim = build_sim(mujoco.MjModel.from_xml_string(XML.replace("<worldbody>", "<worldbody>" + walls)), "mjwarp", 1)
        sim.set_torch_stream()
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("view", (64, 48), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 3.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou

    @pytest.mark.regression("#646")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_hides_transparent_geoms(self):
        """A goal marker at alpha 0 (on a body and in the world): MuJoCo doesn't draw it, nor does ovrtx."""
        goals = '<geom size="0.1" pos="0.3 -0.3 0.1" rgba="0 0 1 0"/><body mocap="true" pos="-0.3 0.3 0.1">'
        goals += '<geom type="box" size="0.1 0.1 0.1" rgba="0 0 1 0"/></body>'
        sim = build_sim(mujoco.MjModel.from_xml_string(XML.replace("<worldbody>", "<worldbody>" + goals)), "mjwarp", 1)
        sim.set_torch_stream()
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("view", (64, 48), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou

    @pytest.mark.regression("#648")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_draws_flexes(self):
        """A cloth, a rope and a soft block (flexes), world 1's 10 cm along x: ovrtx draws them as MuJoCo Warp does."""
        flexes = '<flexcomp name="cloth" type="grid" count="5 5 1" spacing=".08 .08 .08" dim="2" pos="-.15 0 .3">'
        flexes += '<edge equality="false"/></flexcomp><flexcomp name="rope" type="grid" count="6 1 1" dim="1"'
        flexes += ' spacing=".06 .06 .06" radius=".01" pos="0 .3 .3"/><flexcomp name="block" type="grid" dim="3"'
        flexes += ' count="3 2 2" spacing=".06 .06 .06" pos=".25 -.1 .3"/>'
        camera = '<camera name="top" pos="0 0 1.2" xyaxes="1 0 0 0 1 0" fovy="60"/>'
        model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{camera}{flexes}</worldbody></mujoco>")
        sim = build_sim(model, "mjwarp", 2)
        sim.set_torch_stream()
        qpos = sim.data.qpos.numpy()
        x = (model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE) & (model.jnt_axis[:, 0] == 1)
        qpos[1, model.jnt_qposadr[x]] += 0.1
        sim.data.qpos.assign(qpos)
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("top", (96, 72), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.9, iou
        assert (depth[1][0] != depth[1][1]).any()  # each world's own

    @pytest.mark.regression("#587")
    @pytest.mark.skipif(
        not all(importlib.util.find_spec(m) for m in ("ovrtx", "ovphysx", "newton_usd_schemas")),
        reason="needs the ovrtx, physx and newton extras",
    )
    def test_physx_after_ovrtx(self):
        """A PhysX sim made after an ovrtx renderer, in a fresh process, keeps its Newton attributes: a free spin."""
        code = (
            "import mujoco\nfrom robokit.sim import RenderConfig, build_sim\n"
            'm = mujoco.MjModel.from_xml_string(\'<mujoco><option gravity="0 0 0"/><worldbody><body><joint/>'
            '<geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body></worldbody></mujoco>\')\n'
            "RenderConfig(size=(16, 16)).build(build_sim(m, 'mjwarp', 1), 'ovrtx').close()\n"
            "d = mujoco.MjData(m)\nd.qvel[0] = 20.0\nsim = build_sim(m, 'physx', 1, data=d)\nsim.step()\n"
            "print(sim.data.qvel.numpy()[0, 0])\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        assert float(out.split()[-1]) == pytest.approx(20.0, abs=1e-5)  # 19.9994 when PhysX lost them

    @pytest.mark.regression("#594")
    @pytest.mark.skipif(importlib.util.find_spec("ovrtx") is None, reason="needs the ovrtx extra")
    def test_ovrtx_draws_ellipsoids(self):
        """An ellipsoid, which the USD converter has no prim for (the fish's): ovrtx draws it as MuJoCo does."""
        body = '<body name="e" pos="0 0.1 0.2" euler="0 30 0"><freejoint/><geom type="ellipsoid" size="0.12 0.06 0.04"/></body>'
        sim = build_sim(mujoco.MjModel.from_xml_string(XML.replace("<worldbody>", "<worldbody>" + body)), "mjwarp", 1)
        sim.set_torch_stream()
        depth = []
        for name in ("mujoco", "ovrtx"):
            view = RenderConfig("view", (64, 48), depth=True).build(sim, name)
            view.render()
            depth.append(view.depth < 2.0)
            view.close()
        iou = (depth[0] & depth[1]).sum((1, 2)) / (depth[0] | depth[1]).sum((1, 2))
        assert iou.min() > 0.95, iou
