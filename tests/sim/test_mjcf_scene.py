import numpy as np
import pytest


pytest.importorskip("mujoco_warp")  # robokit.sim targets the MuJoCo that MuJoCo Warp brings; older MjSpec differs
mujoco = pytest.importorskip("mujoco")
from robokit.sim import mjcf_scene  # noqa: E402


class TestMjcfScene:
    def test_terrain(self):
        spec = mjcf_scene.build_scene_spec(floor=False)
        origins = mjcf_scene.build_terrain(spec)
        model = spec.compile()
        assert origins.shape == (10, 7, 3)
        assert model.nhfield == 40  # slope, slope_inv, random_rough and wave columns
        assert model.geom(0).name == "terrain_0"
        assert model.hfield(0).name == "hfield_0_3"
        np.testing.assert_array_equal(origins[0, 0], (-36.0, -24.0, 0.0))  # the first flat tile
        np.testing.assert_array_equal(origins[:, 0, 2], 0.0)

    def test_split_joints(self):
        """A link per joint keeps every body's pose at any `qpos`, its mass and MuJoCo's parent-child contact filter."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="a" pos="0 0 1"><joint type="slide" axis="1 0 0"/><joint axis="0 1 0" '
            'pos="0 0 .1"/><geom size=".1" mass="1"/><body name="b" pos=".15 0 0" quat=".9 .1 .2 .3"><joint axis="1 0 0"'
            ' pos=".05 0 0" ref=".3"/><joint type="slide" axis="0 0 1"/><joint type="ball" pos="0 .05 0"/><geom size=".1"'
            ' mass="2"/><body name="c" pos=".1 0 0"><geom size=".05" mass="1"/></body></body></body></worldbody></mujoco>'
        )
        split = mujoco.MjModel.from_xml_string(mjcf_scene.to_mjcf(model, split_joints=True))
        assert (split.nbody, split.nq, split.body("b__j1").parentid[0]) == (
            model.nbody + 3,
            model.nq,
            split.body("b__j0").id,
        )
        bodies = [split.body(model.body(b).name).id for b in range(model.nbody)]
        np.testing.assert_allclose(split.body_mass[bodies], model.body_mass, atol=1e-8)
        data, again, rng = mujoco.MjData(model), mujoco.MjData(split), np.random.default_rng(0)
        for scale in (1.0, 1.0, 0.1, 0.1):  # small: a, b and c overlap
            data.qpos[:] = rng.uniform(-1, 1, model.nq) * scale
            mujoco.mj_normalizeQuat(model, data.qpos)
            again.qpos[:] = data.qpos
            for m, d in ((model, data), (split, again)):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
            np.testing.assert_allclose(again.xpos[bodies], data.xpos, atol=1e-12)
            np.testing.assert_allclose(again.xquat[bodies], data.xquat, atol=1e-12)
            assert again.ncon == data.ncon == 0  # filtered as parent and children

    def test_joint_sim_tracks_with_lag(self):
        """A ramp at `v`, held a step at a time, lags by `2 v / bandwidth`; a held target is reached; `reset` stays."""
        torch = pytest.importorskip("torch")
        from robokit import mdp
        from robokit.env import Action, Env, EnvConfig, Observation, Scene
        from robokit.sim import SimDriver

        urdf = URDF.replace(
            "INERTIAL",
            '<inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>',
        ).replace("MESH", '<geometry><mesh filename="package://absent/link.stl"/></geometry>')  # dropped, never read
        env = Env(
            EnvConfig(
                num_envs=1,
                dt=0.02,
                scene=Scene(mjcf_scene.build_joint_sim(urdf, ["elbow", "shoulder"], 0.02, 40.0).mjm),
                devices={"arm": lambda sim: SimDriver(sim, ["elbow", "shoulder"])},
                actions=Action(mdp.raw_action, device="arm"),
                observations={"q": [Observation(mdp.measurement, device="arm")]},
            )
        )
        sim, device = env.sim, env.device
        model = sim.mjm
        assert env.action_names == ("elbow", "shoulder")
        assert (model.ngeom, model.nu, model.opt.timestep, sim.substeps) == (0, 2, 0.002, 10)
        assert tuple(model.opt.gravity) == (0.0, 0.0, 0.0)
        assert model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
        assert model.dof_armature.tolist() == [10.0, 10.0]
        assert model.actuator_gainprm[:, 0].tolist() == [16000.0, 16000.0]  # kp = 10 bandwidth^2
        speed = torch.tensor([[0.5, -0.25]], device=device)
        for k in range(15):  # 0.3 s of ramp from rest
            obs, *_ = env.step(speed * (k + 1) * env.dt)
        lead = env.dt / 2  # each step holds the ramp's value at its end
        torch.testing.assert_close(obs["q"], speed * (0.3 + lead - 2.0 / 40.0), atol=1e-3, rtol=0)
        target = torch.tensor([[-0.3, 0.6]], device=device)
        for _ in range(10):
            obs, *_ = env.step(target)
        q = obs["q"].clone()
        torch.testing.assert_close(q, target, atol=2e-3, rtol=0)
        torch.testing.assert_close(env.reset(options={"reset_mask": torch.ones(1, dtype=torch.bool)})[0]["q"], q)


URDF = """<robot name="arm">
  <link name="base">INERTIAL<visual>MESH</visual><collision>MESH</collision></link>
  <link name="upper">INERTIAL<collision>MESH</collision></link>
  <link name="lower">INERTIAL</link>
  <joint name="shoulder" type="revolute"><parent link="base"/><child link="upper"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper"/><child link="lower"/><origin xyz="0.3 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="1" velocity="1"/></joint>
  <mujoco><compiler meshdir="absent"/></mujoco>
</robot>"""
