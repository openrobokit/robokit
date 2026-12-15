# pyright: reportArgumentType=false
"""`Sim` on CPU against MuJoCo: steps, substep sensordata, resets, per-world model fields, enclosing captures."""

import copy

import numpy as np
import pytest
import warp as wp

from robokit.xform.numpy import quaternion_to_matrix


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
from robokit.sim import NewtonConfig, SceneConfig, Sim, build_sim  # noqa: E402


XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="cart">
      <joint name="x" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="pole" pos="0 0 0.1">
        <joint name="h" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="x"/><general joint="h" dyntype="integrator" gainprm="1"/></actuator>
  <sensor><jointpos joint="x"/><framepos objtype="body" objname="pole"/></sensor>
  <keyframe><key name="k" qpos="0.1 0.2" qvel="0.3 -0.1" act="0.5" ctrl="1 0.2" time="2"/></keyframe>
</mujoco>
"""
STATE = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time")


class TestSim:
    def test_step_matches_mujoco(self):
        """Two substeps per step follow `mj_step`, and `substep_sensordata[k]` is the `sensordata` after substep `k`."""
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        data.qpos[:], data.ctrl[:] = [0.1, 0.3], [0.5, 0.2]
        sim = build_sim(model, "mjwarp", 3, data=data, substeps=2, device="cpu")
        assert sim.stream is None
        assert sim.data.substep_sensordata.shape == (2, 3, model.nsensordata)
        for _ in range(3):
            sim.step()
            for k in range(2):
                mujoco.mj_step(model, data)
                np.testing.assert_allclose(
                    sim.data.substep_sensordata.numpy()[k], np.tile(data.sensordata, (3, 1)), atol=1e-5
                )
            for field in STATE:
                np.testing.assert_allclose(getattr(sim.data, field).numpy()[1], getattr(data, field), atol=1e-5)
        assert sim._graphs == {}  # the CPU launches directly
        sim.data.qpos.fill_(0.0)
        sim.forward()
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(sim.data.xpos.numpy()[2], data.xpos, atol=1e-6)
        sim.data.qpos.fill_(0.3)
        sim.kinematics()
        sim.com_pos()
        data.qpos[:] = 0.3
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        np.testing.assert_allclose(sim.data.subtree_com.numpy()[2], data.subtree_com, atol=1e-6)

    @pytest.mark.regression("#647")
    def test_contact_on_turning_body(self):
        """A contact on a link that only turns about its origin keeps a finite impedance, which float32 can solve."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="box" size=".1 .1 .1"/><body pos="0 0 .15"><joint axis="0 0 1"/>'
            '<inertial pos="0 0 0" mass=".1" diaginertia="1e-3 1e-3 1e-3"/><geom type="capsule" fromto="0 0 0 .2 0 0"'
            ' size=".06"/></body></worldbody></mujoco>'
        )  # MuJoCo gives the link no translational weight: R = 1e-15 at the palm, 1e15 in the Hessian
        sim = build_sim(model, "mjwarp", 1, device="cpu")
        sim.forward()
        D = sim.data.efc.D.numpy()[0][: int(sim.data.nefc.numpy()[0])]
        assert len(D)
        assert D.max() < 1e8, D

    def test_model_fields(self):
        """Model fields get a row per world once, accept per-world arrays, and change those worlds' physics."""
        model = mujoco.MjModel.from_xml_string(XML)
        sim = build_sim(model, "mjwarp", 3, device="cpu")
        assert sim.model.body_parentid.shape == (model.nbody,)  # shared by every world
        mass = sim.model.body_mass
        assert mass.shape == (3, model.nbody)
        assert sim.model.body_mass is mass
        assert sim._m.body_mass is mass
        friction = wp.zeros((5, model.ngeom), dtype=wp.vec3, device="cpu")  # more rows than worlds: kept
        sim._graphs["step"] = None  # a graph holding the old arrays
        sim.model.geom_friction = friction
        assert sim.model.geom_friction is friction
        assert sim._m.geom_friction is friction
        assert sim._graphs == {}
        sim._graphs["step"] = None
        sim.opt.iterations = 50  # options too drop the graphs, which hold the old ones
        assert sim._m.opt.iterations == 50
        assert sim._graphs == {}
        scale = np.array([1.0, 2.0, 4.0])  # every mass and inertia, so the mass matrix scales too
        sim.model.body_mass = wp.array(np.outer(scale, model.body_mass), dtype=float, device="cpu")
        sim.model.body_inertia = wp.array(scale[:, None, None] * model.body_inertia, dtype=wp.vec3, device="cpu")
        sim.set_const()
        sim.data.ctrl.fill_(1.0)
        sim.step()
        qvel = sim.data.qvel.numpy()[:, 0]
        np.testing.assert_allclose(qvel[0] / qvel, scale, rtol=1e-4)  # the acceleration is 1 / mass
        assert sim.data.nacon.shape == (1,)
        assert not isinstance(sim.data.contact, wp.array)

    def test_mixed_scenes(self):
        """Worlds of different scenes each step as their own scene's sim, and `reset` restores each scene's start."""
        xml = """<mujoco><option timestep="0.01"/><asset><mesh name="m" vertex="{}"/></asset><worldbody>
            <geom type="plane" size="1 1 0.1"/><body pos="0 0 {}"><freejoint/><geom name="a" type="mesh" mesh="m"/>{}
            </body></worldbody></mujoco>"""
        cube = lambda h: " ".join(f"{x} {y} {z}" for x in (-h, h) for y in (-h, h) for z in (-h, h))
        scenes = [
            xml.format(cube(0.05), 0.12, ""),
            xml.format(cube(0.08), 0.3, '<geom type="box" size="0.05 0.05 0.05" pos="0 0 -0.2"/>'),
        ]
        sim = build_sim([mujoco.MjSpec.from_string(x) for x in scenes], "mjwarp", [1, 2], device="cpu")
        own = [build_sim(mujoco.MjModel.from_xml_string(x), "mjwarp", 1, device="cpu") for x in scenes]
        assert sim.nworld == 3
        assert sim.data.qpos.numpy()[:, 2].tolist() == pytest.approx([0.12, 0.3, 0.3])
        for _ in range(50):
            for s in (sim, *own):
                s.step()
        for w, i in enumerate([0, 1, 1]):
            np.testing.assert_allclose(sim.data.qpos.numpy()[w], own[i].data.qpos.numpy()[0], atol=1e-6)
        z = sim.data.qpos.numpy()[:, 2]  # the small cube rests on the floor, the big one on its box
        assert z == pytest.approx([0.05, 0.25, 0.25], abs=0.01)
        sim.reset(wp.array([1, 1, 1], dtype=int, device="cpu"))
        assert sim.data.qpos.numpy()[:, 2].tolist() == pytest.approx([0.12, 0.3, 0.3])
        again = build_sim(
            [mujoco.MjSpec.from_string(x) for x in (*scenes, scenes[0])], "mjwarp", [1, 1, 1], device="cpu"
        )
        assert again.mjm.nmesh == 2  # the small cube's mesh, in scenes 0 and 2, joins the template's once
        with pytest.raises(ValueError, match="no data or key"):  # several scenes start from their own
            build_sim([mujoco.MjSpec.from_string(x) for x in scenes], "mjwarp", [1, 2], data=mujoco.MjData(own[0].mjm))

    @pytest.mark.regression("#856")
    def test_mixed_gravity_is_refused(self):  # each world stepped with the template's gravity: objects fell sideways
        xml = """<mujoco><option gravity="{}"/><worldbody><body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>"""
        specs = [mujoco.MjSpec.from_string(xml.format(g)) for g in ("0 0 -9.81", "0 -9.81 0")]
        with pytest.raises(ValueError, match="gravity"):
            build_sim(specs, "mjwarp", [1, 1], device="cpu")

    def test_set_scenes(self):
        """Swapped-in scenes, larger meshes too, step as a new simulator of them does; other geoms are refused."""
        xml = """<mujoco><option timestep="0.01"/><asset><mesh name="m" vertex="{}"/></asset><worldbody>
            <geom type="plane" size="1 1 0.1"/><body pos="0 0 {}"><freejoint/><geom name="a" type="mesh" mesh="m"/>{}
            </body></worldbody></mujoco>"""
        cube = lambda h: " ".join(f"{x} {y} {z}" for x in (-h, h) for y in (-h, h) for z in (-h, h))
        ball = " ".join(map(str, 0.06 * np.random.default_rng(0).normal(size=(40, 3)).ravel()))  # a larger mesh
        box = '<geom type="box" size="0.05 0.05 0.05" pos="0 0 -0.2"/>'
        template = xml.format(cube(0.08), 0.3, box)
        specs = lambda *xs: [mujoco.MjSpec.from_string(x) for x in xs]
        sim = build_sim(specs(template, xml.format(cube(0.05), 0.12, "")), "mjwarp", [0, 2], device="cpu")
        second = (template, xml.format(ball, 0.2, ""))
        sim.set_scenes(specs(*second))
        fresh = build_sim(specs(*second), "mjwarp", [0, 2], device="cpu")
        assert sim.data.qpos.numpy()[:, 2].tolist() == pytest.approx([0.2, 0.2])
        for _ in range(50):
            sim.step()
            fresh.step()
        np.testing.assert_allclose(sim.data.qpos.numpy(), fresh.data.qpos.numpy(), atol=1e-6)
        scenes = specs(*second)
        sim.set_scenes(scenes)
        scenes[1] = specs(xml.format(cube(0.05), 0.12, ""))[0]  # the same list, edited: merged again
        sim.set_scenes(scenes)
        assert sim.data.qpos.numpy()[:, 2].tolist() == pytest.approx([0.12, 0.12])
        with pytest.raises(ValueError, match="scenes must"):  # no scene with the box: other geoms
            sim.set_scenes(specs(second[1], second[1]))

    def test_static_rows(self):
        """A world's new static body rows place its static geoms at its next `reset`, as MuJoCo does for that scene."""
        xml = """<mujoco><option timestep="0.01"/><worldbody><geom type="plane" size="2 2 0.1"/>
            <body pos="{} 0 0" euler="0 0 90"><body pos="0.1 0 0.05"><geom type="box" size="0.2 0.2 0.1" pos="0 0 0.05"
            euler="0 0 30"/></body></body><body pos="0.5 0 0.5"><freejoint/><geom size="0.05"/></body></worldbody></mujoco>"""
        scenes = [xml.format(x) for x in (-0.5, 0.5)]
        cpu = []  # each scene's static geoms' places, by MuJoCo
        for x in scenes:
            model = mujoco.MjModel.from_xml_string(x)
            data = mujoco.MjData(model)
            mujoco.mj_kinematics(model, data)
            cpu.append((data.geom_xpos.copy(), data.geom_xmat.reshape(-1, 3, 3).copy()))
        sim = build_sim([mujoco.MjSpec.from_string(x) for x in scenes], "mjwarp", [1, 1], device="cpu")

        def check(scene: list):
            for w, i in enumerate(scene):
                np.testing.assert_allclose(sim.data.geom_xpos.numpy()[w], cpu[i][0], atol=1e-6)
                R = quaternion_to_matrix(sim.data.geom_xquat.numpy()[w])
                np.testing.assert_allclose(R, cpu[i][1], atol=1e-6)

        check([0, 1])
        for f in ("body_pos", "body_quat", "geom_pos", "geom_quat"):  # the worlds swap scenes' rows
            getattr(sim.model, f).assign(getattr(sim.model, f).numpy()[[1, 0]])
        sim.reset(wp.array([1, 0], dtype=int, device="cpu"))
        check([1, 1])  # world 1's new rows wait for its reset
        sim.reset(wp.array([0, 1], dtype=int, device="cpu"))
        check([1, 0])
        for _ in range(100):
            sim.step()
        z = sim.data.qpos.numpy()[:, 2]  # world 0's ball rests on the box (top at 0.2), world 1's on the floor
        assert z == pytest.approx([0.25, 0.05], abs=0.01)

    @pytest.mark.regression("#602")
    def test_reset_batch_repositions_only_selected_world(self):
        """A partial reset copies the edited model and its derived state back to only the selected world."""
        torch = pytest.importorskip("torch")
        xml = XML.replace("<worldbody>", '<worldbody><geom type="box" size=".05 .03 .02" pos="1 0 0"/>')
        xml = xml.replace('<geom type="capsule"', '<site size=".01" pos="0 0 .2"/><geom type="capsule"')
        model = mujoco.MjModel.from_xml_string(xml)
        sim = build_sim(model, "mjwarp", 2, device="cpu")

        def edit(scratch: Sim, _ids: "torch.Tensor"):
            scratch.data.torch.qpos[0] = torch.tensor([0.3, 0.5])
            wp.to_torch(scratch.model.geom_pos)[0, 0, 0] = 2

        sim.reset_batch(edit, torch.tensor([1]), ("geom_pos",), 0, True)
        np.testing.assert_allclose(sim.data.qpos.numpy(), [[0, 0], [0.3, 0.5]], atol=1e-6)
        np.testing.assert_allclose(sim.data.geom_xpos.numpy()[:, 0, 0], [1, 2], atol=1e-6)
        native = mujoco.MjData(model)
        native.qpos[:] = [0.3, 0.5]
        mujoco.mj_kinematics(model, native)
        for field in ("xmat", "ximat", "geom_xmat", "site_xmat"):
            rotations = getattr(sim.data.torch, field)[1].numpy()
            expected = getattr(native, field).reshape(-1, 3, 3)
            np.testing.assert_allclose(rotations, expected, atol=1e-6)

    @pytest.mark.regression("#602")
    def test_pose_refresh_moves_attached_camera(self) -> None:
        torch = pytest.importorskip("torch")
        xml = XML.replace('<body name="cart">', '<body name="cart"><camera pos=".3 0 1"/><light pos=".2 0 1"/>')
        sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2, device="cpu")
        data = sim.data.torch

        def edit(scratch: Sim, _ids: "torch.Tensor"):
            scratch.data.torch.qpos[0, 0] = 0.8

        sim.reset_batch(edit, torch.tensor([1]), (), 0, "kinematics")
        torch.testing.assert_close(data.cam_xpos[:, 0, 0], torch.tensor([0.3, 1.1]))
        torch.testing.assert_close(data.light_xpos[:, 0, 0], torch.tensor([0.2, 1.0]))
        data.qvel[:, 0] = 1.0
        sim.step(refresh="kinematics", rollout=True)
        torch.testing.assert_close(data.cam_xpos[:, 0, 0], data.qpos[:, 0] + 0.3)
        torch.testing.assert_close(data.light_xpos[:, 0, 0], data.qpos[:, 0] + 0.2)

    @pytest.mark.regression("#696")
    def test_start_with_more_contacts_than_buffers(self):
        """A start whose contacts overflow `nconmax` builds, as LIBERO's objects in its fixtures do; steps cap them."""
        xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
        xml += '<body pos="0 0 .04"><freejoint/><geom type="box" size=".05 .05 .05"/></body></worldbody></mujoco>'
        model = mujoco.MjModel.from_xml_string(xml)  # the box starts 1 cm into the floor: 4 contacts
        sim = build_sim(model, "mjwarp", 2, device="cpu", nconmax=2, njmax=8)
        sim.step()
        assert np.isfinite(sim.data.qpos.numpy()).all()

    @pytest.mark.regression("#654")
    def test_set_random_repeats_under_a_torch_seed(self):
        """Domain randomization draws from the sim's generator, seeded by `torch.manual_seed`: seeded builds repeat."""
        torch = pytest.importorskip("torch")
        model = mujoco.MjModel.from_xml_string(XML)
        draws = []
        for _ in range(2):
            torch.manual_seed(0)
            sim = build_sim(model, "mjwarp", 4, device="cpu")
            sim.set_random("geom_friction", (0, 0), 0.5, 1.0)
            sim.set_random("body_mass", (1,), 1.0, 2.0)
            draws.append((sim.model.geom_friction.numpy()[:, 0, 0], sim.model.body_mass.numpy()[:, 1]))
        np.testing.assert_array_equal(draws[0][0], draws[1][0])
        np.testing.assert_array_equal(draws[0][1], draws[1][1])
        assert len(set(draws[0][0].tolist())) == 4  # a draw per world

    @pytest.mark.regression("#655")
    def test_reseed_redraws_as_a_seeded_build(self):
        """`reseed` redraws the sim's own randomization from the unrandomized model, as a build under that seed."""
        torch = pytest.importorskip("torch")
        model = mujoco.MjModel.from_xml_string(XML)

        def build(seed: int) -> Sim:
            torch.manual_seed(seed)
            sim = build_sim(model, "mjwarp", 4, device="cpu")
            sim.set_random("body_mass", (1,), 1.0, 2.0)
            sim.set_random("body_mass", (1,), -0.1, 0.1, add=True)  # an offset of the first draw
            return sim

        first, other = build(0), build(1)
        mass = first.model.body_mass.numpy()[:, 1].copy()
        assert not np.array_equal(other.model.body_mass.numpy()[:, 1], mass)
        other.reseed(0)
        np.testing.assert_array_equal(other.model.body_mass.numpy()[:, 1], mass)

    def test_resized(self):
        """`resized` keeps the start, substeps, sizes and device, and splits the worlds evenly over several scenes."""
        model = mujoco.MjModel.from_xml_string(XML)
        sim = build_sim(model, "mjwarp", 1, substeps=2, njmax=50, key="k", device="cpu").resized(4)
        assert (sim.nworld, sim.substeps, sim._d.njmax, sim.device.is_cpu) == (4, 2, 50, True)
        np.testing.assert_allclose(sim.data.qpos.numpy(), np.tile([0.1, 0.2], (4, 1)), atol=1e-7)
        heavy = mujoco.MjSpec.from_string(XML.replace('mass="1"', 'mass="4"'))
        first = build_sim([mujoco.MjSpec.from_string(XML), heavy], "mjwarp", [1, 1], device="cpu")
        mixed = first.resized(4)
        assert mixed.model.body_mass.numpy()[:, 1].tolist() == [1, 1, 4, 4]
        assert mixed.mjm is first.mjm  # the scenes merged once
        with pytest.raises(ValueError, match="in proportion"):
            first.resized(3)

    def test_enclosing_capture(self):
        """Inside an enclosing capture, here Warp's on the CPU, a step records its kernels instead of running them."""
        sim = build_sim(mujoco.MjModel.from_xml_string(XML), "mjwarp", 2, device="cpu")
        sim.data.ctrl.fill_(1.0)
        with wp.ScopedCapture(device="cpu") as capture:
            sim.step()
        assert sim.data.time.numpy().tolist() == [0.0, 0.0]
        wp.capture_launch(capture.graph)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(sim.data.time.numpy(), [0.02, 0.02], atol=1e-7)


# a closed four-bar: two cranks on a fixed base, a coupler on the first pinned (`connect`) to the second's tip
LOOP = (
    '<mujoco><option timestep="0.005"/><worldbody><body name="base" pos="0 0 1">'
    '<body name="l" pos="0 -.2 0"><joint axis="1 0 0" damping=".1"/><geom type="capsule" fromto="0 0 0 0 0 .5" size=".02"/>'
    '<body name="c" pos="0 0 .5"><joint axis="1 0 0"/><geom type="capsule" fromto="0 0 0 0 .4 0" size=".02"/></body></body>'
    '<body name="r" pos="0 .2 0" euler="20 0 0"><joint axis="1 0 0"/><geom type="capsule" fromto="0 0 0 0 0 .5" size=".02"/>'
    '</body></body></worldbody><equality><connect body1="c" body2="r" anchor="0 .4 0"/></equality>'
    '<contact><exclude body1="l" body2="c"/><exclude body1="c" body2="r"/></contact></mujoco>'
)


class TestNewton:
    @pytest.mark.regression("#611")
    def test_closed_loop(self):
        """A four-bar closed by a `connect` equality: Newton keeps it as MuJoCo does (no loop joint) and moves alike."""
        pytest.importorskip("newton")
        model = mujoco.MjModel.from_xml_string(LOOP)
        sim = build_sim(model, "newton", 1, substeps=20, device="cpu")
        data = mujoco.MjData(model)
        sim.data.qpos.assign(data.qpos[None])
        sim.step()
        mujoco.mj_step(model, data, 20)
        np.testing.assert_allclose(sim.data.qpos.numpy()[0], data.qpos, atol=1e-3)

    @pytest.mark.parametrize("solver", ["mjwarp", "featherstone"])
    def test_matches_mujoco(self, solver: str):
        """A cart pendulum on one body (one Newton joint) steps from a written `qpos`, acts and senses like MuJoCo."""
        pytest.importorskip("newton")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.01"/><worldbody><body name="b"><joint name="x" type="slide" axis="1 0 0"/>'
            '<joint name="y" axis="0 1 0"/><geom size="0.05" pos="0 0 -0.3" mass="1"/></body></worldbody>'
            '<actuator><motor joint="x" gear="2"/><position joint="y" kp="2" ctrlrange="-0.1 0.1"/></actuator><sensor>'
            '<framepos name="p" objtype="xbody" objname="b"/><framezaxis name="z" objtype="xbody" objname="b"/>'
            '<subtreelinvel name="v" body="b"/></sensor></mujoco>'
        )
        config = NewtonConfig(solver=solver)
        sim, data = build_sim(model, config, 2, substeps=2, device="cpu"), mujoco.MjData(model)
        data.qpos[1], data.ctrl[:] = 0.2, [0.5, 0.3]
        sim.data.qpos.assign(np.tile(data.qpos, (2, 1)))  # no `forward()`: `step()` starts from it as written
        sim.data.ctrl.assign(np.tile(data.ctrl, (2, 1)))
        for _ in range(25):
            sim.step()
            for k in range(2):
                mujoco.mj_forward(model, data)  # sensors of the state before the substep, as MuJoCo Warp records
                np.testing.assert_allclose(sim.data.substep_sensordata.numpy()[k, 1], data.sensordata, atol=1e-4)
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(sim.data.qpos.numpy()[1], data.qpos, atol=1e-4)
            np.testing.assert_allclose(sim.data.xpos.numpy()[1], data.xpos, atol=1e-4)

    def test_scenes(self):
        """Each world lands on its own scene's ball: Newton builds every world from its scene."""
        pytest.importorskip("newton")
        xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .5"><freejoint/><geom size=".1"/>'
        xml += "</body></worldbody></mujoco>"
        scenes = [mujoco.MjSpec.from_string(xml), mujoco.MjSpec.from_string(xml.replace('size=".1"', 'size=".2"'))]
        sim = build_sim(scenes, "newton", [1, 1], substeps=300, device="cpu")
        sim.step()
        np.testing.assert_allclose(sim.data.qpos.numpy()[:, 2], [0.1, 0.2], atol=2e-3)

    @pytest.mark.regression("#647")
    def test_picture_mocap_bodies(self):
        """Mocap bodies of pictures only stay out of Newton's model and still move; a colliding one carries the ball."""
        pytest.importorskip("newton")
        marks = "".join(
            f'<body name="m{i}" mocap="true"><geom size=".01" contype="0" conaffinity="0"/></body>' for i in range(9)
        )
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><option timestep="0.005"/><worldbody>{marks}<body name="paddle" mocap="true" pos="0 0 .1">'
            '<geom type="box" size=".3 .3 .1"/></body><body pos="0 0 .5"><freejoint/><geom size=".05" mass="1"/></body>'
            "</worldbody></mujoco>"
        )
        sim = build_sim(model, "newton", 2, substeps=150, device="cpu")
        assert sim.newton_model.body_count == 2 * 2  # each world's paddle and ball
        mocap = sim.data.mocap_pos.numpy()
        mocap[1, -1, 2], mocap[:, 0] = 0.2, [0.5, 0.0, 1.0]  # world 1's paddle 0.1 m higher; a mark moved
        sim.data.mocap_pos.assign(mocap)
        sim.step()  # 0.75 s: onto each world's paddle
        np.testing.assert_allclose(sim.data.qpos.numpy()[:, 2], [0.25, 0.35], atol=2e-3)
        np.testing.assert_allclose(sim.data.xpos.numpy()[:, model.body("m0").id], [[0.5, 0.0, 1.0]] * 2, atol=1e-6)

    @pytest.mark.regression("#584")
    def test_free_joint_damping(self):
        """A damped free joint spins down in Newton as in MuJoCo: Newton's importer drops its damping, which we push."""
        pytest.importorskip("newton")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody><body><joint type="free" damping="0.05"/>'
            '<geom size="0.1" mass="1"/></body></worldbody></mujoco>'
        )
        sim, data = build_sim(model, "newton", 1, substeps=10, device="cpu"), mujoco.MjData(model)
        data.qvel[5] = 3.0
        sim.data.qvel.assign(data.qvel[None])
        sim.step()
        mujoco.mj_step(model, data, 10)
        np.testing.assert_allclose(sim.data.qvel.numpy()[0, 5], data.qvel[5], rtol=1e-3)  # 3 rad/s spun down to 0.92

    @pytest.mark.parametrize("solver", ["mjwarp", "featherstone"])
    def test_free_body(self, solver: str):
        """A spinning free body (its center of mass off its origin) takes a wrench and, from a reset, a world's mass."""
        pytest.importorskip("newton")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.005" gravity="0 0 -1"/><worldbody><body name="b" euler="10 20 30"><freejoint/>'
            '<geom type="box" size="0.1 0.2 0.3" pos="0.05 0 0.1" mass="2"/></body></worldbody></mujoco>'
        )
        config = NewtonConfig(solver=solver)
        sim = build_sim(model, config, 2, substeps=4, device="cpu")
        mass = sim.model.body_mass.numpy()
        mass[1, 1] *= 2  # world 1's, from its reset
        sim.model.body_mass.assign(mass)
        sim.set_const()
        sim.reset(wp.array([False, True], device="cpu"))  # on the sim's device: a CUDA mask segfaults a CPU kernel
        atol = 2e-4 if solver == "mjwarp" else 5e-3  # Featherstone integrates the center of mass, MuJoCo the origin
        heavy = copy.deepcopy(model)
        heavy.body_mass[1] *= 2
        worlds = [mujoco.MjData(model), mujoco.MjData(heavy)]
        qvel, xfrc = np.array([0.1, 0.0, 0.2, 1.0, 2.0, 3.0]), np.array([[0, 0, 0, 0, 0, 0], [0.5, 0, 1, 0.1, 0, 0.2]])
        for w, data in enumerate(worlds):
            data.qvel[:], data.xfrc_applied[1] = qvel, xfrc[w]
        sim.data.qvel.assign(np.tile(qvel, (2, 1)))
        sim.data.xfrc_applied.assign(np.stack([np.zeros((2, 6)), [np.zeros(6), xfrc[1]]]))
        for _ in range(10):
            sim.step()
            for w, (m, data) in enumerate(zip((model, heavy), worlds)):
                for _ in range(4):
                    mujoco.mj_step(m, data)
                np.testing.assert_allclose(sim.data.qpos.numpy()[w], data.qpos, atol=atol)
                np.testing.assert_allclose(sim.data.qvel.numpy()[w], data.qvel, atol=atol)


class TestPhysX:
    @pytest.mark.regression("#611")
    def test_closed_loop(self):
        """A four-bar closed by a `connect` equality runs in PhysX, its loop closed (the converter's ball joint)."""
        pytest.importorskip("ovphysx")
        if not wp.is_cuda_available():
            pytest.skip("PhysX runs on CUDA")
        model, data = mujoco.MjModel.from_xml_string(LOOP), None
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        c, r = model.body("c").id, model.body("r").id
        pin = lambda d: d.xpos[c] + d.xmat[c].reshape(3, 3) @ [0, 0.4, 0]  # the coupler's end, in the world
        on_r = data.xmat[r].reshape(3, 3).T @ (pin(data) - data.xpos[r])  # where it sits on the rocker: MuJoCo's anchor
        sim = build_sim(model, "physx", 1, substeps=20)
        for _ in range(10):
            sim.step()
        x, R = sim.data.xpos.numpy()[0], quaternion_to_matrix(sim.data.xquat.numpy()[0])
        gap = (x[c] + R[c] @ [0, 0.4, 0]) - (x[r] + R[r] @ on_r)
        assert np.linalg.norm(gap) < 0.01, gap

    def test_matches_mujoco(self):
        """Welded links, a hinge's range past 0, spinning boxes, a turned mocap body and actuators PhysX lacks match."""
        pytest.importorskip("ovphysx")
        if not wp.is_cuda_available():
            pytest.skip("PhysX runs on CUDA")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.002"/><worldbody><body pos="0 0 1"><joint name="a" axis="0 1 0" damping="0.1"/>'
            '<geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" contype="0" conaffinity="0"/>'
            '<body name="weld" pos=".3 0 0" quat="0.7 0 0.7 0"><body pos="0 0 .05"><joint name="b" axis="1 0 0" range="10 170"'
            ' armature="0.01"/><geom type="capsule" fromto="0 0 0 0 0 .3" size=".02" contype="0" conaffinity="0"/>'
            '</body></body></body><body pos="1 0 1"><freejoint/><geom type="box" size=".1 .05 .02" pos=".1 .05 0"'
            ' contype="0" conaffinity="0"/></body><body pos="0 1 1"><joint name="s" type="slide" axis="1 0 0"/><joint axis="0 0 1"/>'
            '<geom type="box" size=".1 .05 .02" pos=".1 0 0" contype="0" conaffinity="0"/></body>'
            '<body mocap="true" pos="0 2 1"><geom size=".05" contype="0" conaffinity="0"/><body><joint axis="0 1 0"/>'
            '<geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" contype="0" conaffinity="0"/></body></body>'
            '</worldbody><actuator><position joint="a" kp="20" kv="1"/><position joint="b" kp="2" kv="0.1" timeconst="0.05"/>'
            '<general joint="s" gaintype="affine" gainprm="5 0 -2"/></actuator></mujoco>'
        )
        data = mujoco.MjData(model)
        data.qpos[1], data.qvel[2:10], data.ctrl[:], data.act[0] = 1.5, [0.3, 0.1, 0, 1, 2, 3, 0.5, 2], [0.4, 1, 1], 1.5
        data.mocap_quat[0] = [0.5**0.5, 0.5**0.5, 0, 0]  # the pendulum's hinge turned upright: it no longer swings
        sim = build_sim(model, "physx", 2, data=data, substeps=50)
        sim.data.ctrl.assign(np.tile(data.ctrl, (2, 1)))
        for _ in range(2):  # 0.2 s
            sim.step()
            for _ in range(50):
                mujoco.mj_step(model, data)
            np.testing.assert_allclose(sim.data.qpos.numpy()[1], data.qpos, atol=0.03)  # PhysX drives are implicit
        sim.close()

    @pytest.mark.regression("#647")
    def test_tendons(self):
        """A spatial tendon's actuator and another's spring swing a hinge in PhysX as in MuJoCo."""
        pytest.importorskip("ovphysx")
        if not wp.is_cuda_available():
            pytest.skip("PhysX runs on CUDA")
        path = '<site site="anchor"/><site site="tip"/>'
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody><site name="anchor" pos="0 .1 1"/>'
            '<body pos="0 0 1"><joint axis="1 0 0" damping="0.5" armature="0.001"/><site name="tip" pos="0 0 -.2"/>'
            '<geom type="capsule" fromto="0 0 0 0 0 -.3" size=".02" contype="0" conaffinity="0"/></body></worldbody>'
            f'<tendon><spatial name="pull">{path}</spatial><spatial stiffness="50" springlength=".25">{path}</spatial>'
            '</tendon><actuator><position tendon="pull" kp="100"/></actuator></mujoco>'
        )
        data = mujoco.MjData(model)
        data.ctrl[0] = 0.15
        sim = build_sim(model, "physx", 2, data=data, substeps=50)
        sim.data.ctrl.fill_(0.15)
        for _ in range(5):  # 0.5 s
            sim.step()
            for _ in range(50):
                mujoco.mj_step(model, data)
            np.testing.assert_allclose(sim.data.qpos.numpy()[1], data.qpos, atol=0.02)
        assert data.qpos[0] > 0.2  # it swung
        sim.close()

    @pytest.mark.regression("#649")
    def test_joint_equalities(self):
        """PhysX holds a one-joint equality's hinge at its position and a two-joint one's follower to its leader."""
        pytest.importorskip("ovphysx")
        if not wp.is_cuda_available():
            pytest.skip("PhysX runs on CUDA")
        arm = '<geom type="capsule" fromto="0 0 0 .2 0 0" size=".02"/></body>'
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><compiler angle="radian"/><option timestep="0.005" gravity="0 0 0"><flag contact="disable"/>'
            '</option><worldbody><body pos="0 0 1"><joint type="slide" range="-1 1"/><geom size=".05"/>'
            f'<body><joint name="a" axis="0 1 0" range="-.5 1.5"/>{arm}<body><joint name="b" range="-1 .6"/>{arm}'
            f'<body><joint name="c" axis="0 0 1" range="-1 1"/>{arm}</body></worldbody><equality>'
            '<joint joint1="b" joint2="a" polycoef=".1 -.5 0 0 0"/><joint joint1="c" polycoef=".3 0 0 0 0"/></equality>'
            '<actuator><position joint="a" kp="20" kv="1"/></actuator></mujoco>'
        )
        sim = build_sim(model, "physx", 2, dt=0.02)
        sim.data.ctrl.fill_(0.6)
        for _ in range(100):  # 2 s
            sim.step()
        np.testing.assert_allclose(sim.data.qpos.numpy()[:, 1:], [[0.6, -0.2, 0.3]] * 2, atol=0.01)
        sim.close()

    @pytest.mark.regression("#561")
    def test_mocap_exclude(self):
        """A mocap palm's `<exclude>` of a link two joints down holds in PhysX: the link inside the palm stays put."""
        pytest.importorskip("ovphysx")
        if not wp.is_cuda_available():
            pytest.skip("PhysX runs on CUDA")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option gravity="0 0 0"/><worldbody><body name="palm" mocap="true" pos="0 0 1">'
            '<geom type="box" size=".05 .05 .05"/><body><joint axis="0 1 0" damping="1"/>'
            '<inertial pos="0 0 0" mass=".01" diaginertia="1e-5 1e-5 1e-5"/><body name="finger" pos=".03 .06 0">'
            '<joint axis="0 0 1" damping="1"/><geom type="capsule" fromto="0 0 0 .2 0 0" size=".02"/></body></body>'
            '</body></worldbody><contact><exclude body1="palm" body2="finger"/></contact></mujoco>'
        )
        sim = build_sim(model, "physx", 2, substeps=50)
        sim.step()  # 0.1 s
        np.testing.assert_allclose(sim.data.qpos.numpy(), 0.0, atol=1e-3)
        sim.close()


SPEC = """<mujoco><asset><mesh name="m" vertex="0 0 0 0.1 0 0 0 0.1 0 0 0 0.1 0.1 0.1 0.1"/></asset><worldbody>
  <body name="hand" pos="0 0 0.5"><freejoint/><geom name="palm" size="0.1"/><geom type="mesh" mesh="m"/></body>
  <geom name="table" type="box" size="1 1 0.1" pos="0 0 -0.1"/>
  <geom name="wall" type="box" size="0.1 1 1" pos="3 0 0"/>
</worldbody><contact><pair geom1="palm" geom2="table"/><pair geom1="palm" geom2="wall" condim="6"/></contact>
<equality><weld body1="hand" solref="-100 -10"/></equality></mujoco>"""


class TestBuildSpec:
    def test_geometry(self):
        """Pairs that never come near `qpos_ref` go, and `collide` and `condim` pick geoms by name or body name."""
        spec = mujoco.MjSpec.from_string(SPEC)
        qpos_ref = np.array([[0, 0, 0.11, 1, 0, 0, 0], [0, 0, 2.0, 1, 0, 0, 0]])  # 1 cm over the table, then high
        near = SceneConfig(qpos_ref=qpos_ref, max_hull_vertices=4).apply(spec).compile()
        assert near.npair == 1
        assert {near.geom(near.pair_geom1[0]).name, near.geom(near.pair_geom2[0]).name} == {
            "palm",
            "table",
        }
        assert SceneConfig(qpos_ref=qpos_ref, reach=0.005).apply(spec).compile().npair == 0
        assert SceneConfig(max_hull_vertices=4).apply(spec).meshes[0].maxhullvert == 4
        assert len(spec.pairs) == 2
        assert spec.meshes[0].maxhullvert == -1
        model = SceneConfig(collide="palm|table", condim=1).apply(spec).compile()
        assert model.geom_contype.tolist() == [1, 0, 1, 0]  # table, wall, palm, the unnamed mesh (body "hand")
        assert model.geom_condim.tolist() == [1, 3, 1, 3]
        assert model.pair_dim.tolist() == [1, 1]
        model = SceneConfig(condim=1, condim_geoms="hand").apply(spec).compile()
        assert model.geom_condim.tolist() == [3, 3, 3, 1]
        assert model.pair_dim.tolist() == [3, 6]  # pairs keep theirs when only some geoms are capped
