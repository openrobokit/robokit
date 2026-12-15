"""The neural backend on the CPU: layouts against MuJoCo, steps inverting targets, a fit, supermimic's replay."""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
sim = pytest.importorskip("robokit.sim")
pytestmark = pytest.mark.torch

XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="mount" pos="0.1 0.2 0.5" quat="0.9 0.1 0.3 0.2" mocap="true"/>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom type="box" size=".2 .1 .05" mass="2"/>
      <body pos=".2 0 0">
        <joint name="hip" axis="0 1 0" damping=".1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".03"/>
        <body pos="0 0 -.3"><joint name="knee" type="slide" axis="0 0 1" range="-.1 .1"/><geom size=".04"/></body>
      </body>
    </body>
    <body name="cube" pos=".5 0 .3"><freejoint/><geom type="box" size=".05 .05 .05" mass=".2"/></body>
  </worldbody>
  <actuator><position joint="hip" kp="20"/><position joint="knee" kp="200"/></actuator>
</mujoco>
"""


def _random_worlds(mjm: "mujoco.MjModel", n: int, seed: int = 0) -> list:
    """`n` MjData at random positions and velocities (unit quaternions), forwarded."""
    rng, worlds = np.random.default_rng(seed), []
    for _ in range(n):
        d = mujoco.MjData(mjm)
        d.qpos[:] = rng.normal(size=mjm.nq)
        for a in (3, 12):
            d.qpos[a : a + 4] /= np.linalg.norm(d.qpos[a : a + 4])
        d.qvel[:] = rng.normal(size=mjm.nv)
        mujoco.mj_forward(mjm, d)
        worlds.append(d)
    return worlds


def _stack(worlds: list, field: str) -> "torch.Tensor":
    return torch.tensor(np.stack([getattr(d, field) for d in worlds]), dtype=torch.float32)


class TestNeuralDynamics:
    @pytest.mark.parametrize("frame", [None, "mount"])
    def test_layout_round_trips_mujoco_state(self, frame):
        mjm = mujoco.MjModel.from_xml_string(XML)
        worlds = _random_worlds(mjm, 3)
        qpos, qvel, xpos, xquat = (_stack(worlds, f) for f in ("qpos", "qvel", "xpos", "xquat"))
        layout = sim.Layout.build(mjm, base=True, frame=frame)
        assert (layout.free_qpos, layout.qpos, layout.dof) == ((0, 9), (7, 8), (6, 7))
        S = layout.state(qpos, qvel, xpos, xquat)
        if frame is None:  # the base: MuJoCo's own frame, its world angular velocity
            R = torch.tensor(np.stack([d.xmat[2].reshape(3, 3) for d in worlds]), dtype=torch.float32)
            torch.testing.assert_close(S[1], R, atol=1e-5, rtol=0)
            torch.testing.assert_close(S[3], (R @ qvel[:, 3:6, None])[..., 0], atol=1e-5, rtol=0)
        qpos1, qvel1 = torch.zeros_like(qpos), torch.zeros_like(qvel)
        layout.set_state(S, qpos1, qvel1, xpos, xquat)
        for a in (3, 12):  # q and -q: one rotation
            qpos1[:, a : a + 4] *= torch.sign((qpos1[:, a : a + 4] * qpos[:, a : a + 4]).sum(-1, keepdim=True))
        torch.testing.assert_close(qpos1, qpos, atol=1e-5, rtol=0)
        torch.testing.assert_close(qvel1, qvel, atol=1e-5, rtol=0)
        torch.testing.assert_close(layout.flatten(layout.unflatten(layout.flatten(S))), layout.flatten(S))
        flat = layout.flatten(S)
        qpos.add_(1.0), qvel.add_(1.0)  # a sim step writes qpos in place: the state holds copies
        torch.testing.assert_close(layout.flatten(S), flat)

    @pytest.mark.parametrize(("base", "drift"), [(True, 0.625), (False, None)])
    def test_step_inverts_targets(self, base, drift):
        mjm = mujoco.MjModel.from_xml_string(XML)
        worlds = _random_worlds(mjm, 5, seed=1)
        layout = sim.Layout.build(mjm, base=base)
        model = sim.NeuralDynamics(layout, control=2, hidden=(16,), dt=0.02, drift=drift, dtype=torch.float32)
        d = 0.1 * torch.randn(layout.increment_dim, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            model.out_norm.mean.copy_(d)  # an untrained network outputs zeros: every world steps by `d`
            S = layout.state(_stack(worlds, "qpos"), _stack(worlds, "qvel"))
            S1 = model(S, torch.zeros(5, 2))
        torch.testing.assert_close(model.targets(S, S1), d.expand(5, -1), atol=1e-4, rtol=0)

    def test_fit_lowers_window_loss(self):
        from robokit.helpers.rl.supermimic import Replay

        mjm = mujoco.MjModel.from_xml_string(XML)
        layout, n, steps, substeps = sim.Layout.build(mjm, base=True), 32, 40, 4
        fields = {"s": ((layout.dim,), torch.float32), "s1": ((layout.dim,), torch.float32)}
        replay = Replay(steps, n, {**fields, "u": ((2,), torch.float32), "cut": ((), torch.bool)}, device="cpu")
        rng, worlds = np.random.default_rng(2), [mujoco.MjData(mjm) for _ in range(n)]
        state = lambda: layout.flatten(layout.state(_stack(worlds, "qpos"), _stack(worlds, "qvel")))
        model = sim.NeuralDynamics(
            layout, control=2, hidden=(64, 64), dt=substeps * 0.005, drift=0.5, dtype=torch.float32
        )
        for t in range(steps):  # random position targets, held 10 steps
            if t % 10 == 0:
                u = rng.uniform(-1, 1, size=(n, 2))
            s = state()
            for d, ctrl in zip(worlds, u):
                d.ctrl[:] = ctrl
                for _ in range(substeps):
                    mujoco.mj_step(mjm, d)
            row = {
                "s": s,
                "s1": state(),
                "u": torch.tensor(u, dtype=torch.float32),
                "cut": torch.zeros(n, dtype=torch.bool),
            }
            replay.add(row)
            model.update_norms(layout.unflatten(s), layout.unflatten(row["s1"]), row["u"])
        opt, losses = torch.optim.Adam(model.parameters(), lr=1e-3), []
        torch.manual_seed(0)
        for _ in range(150):
            w = replay.windows(64, 4)
            loss, _ = model.window_loss(
                layout.unflatten(w["s"][:, 0]), w["u"], None, layout.unflatten(w["s1"]), w["mask"]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        assert np.mean(losses[-10:]) < 0.3 * np.mean(losses[:10])

    def test_neural_sim_from_checkpoint(self, tmp_path):
        pytest.importorskip("mujoco_warp")
        from robokit.sim import NeuralConfig, build_sim

        mjm = mujoco.MjModel.from_xml_string(XML)
        layout = sim.Layout.build(mjm)
        model = sim.NeuralDynamics(layout, control=2, hidden=(16,), dt=0.02, dtype=torch.float32)
        with torch.no_grad():  # an untrained network outputs zeros: every world steps by the mean increment
            model.out_norm.mean.copy_(
                0.1 * torch.randn(layout.increment_dim, generator=torch.Generator().manual_seed(0))
            )
        torch.save(model, tmp_path / "model.pt")
        sims = [
            build_sim(mjm, NeuralConfig(m), 3, substeps=4, device="cpu") for m in (model, str(tmp_path / "model.pt"))
        ]
        for s in sims:
            s.step()
        torch.testing.assert_close(sims[1].data.torch.qpos, sims[0].data.torch.qpos)
        d = mujoco.MjData(mjm)  # body poses from the predicted state, as MuJoCo's forward
        d.qpos[:] = sims[0].data.qpos.numpy()[0]
        mujoco.mj_forward(mjm, d)
        xpos = torch.tensor(d.xpos, dtype=torch.float32)
        torch.testing.assert_close(sims[0].data.torch.xpos[0], xpos, atol=1e-5, rtol=0)

    @pytest.mark.regression("#646")
    def test_neural_sim_steps_on_torch_default_stream(self):
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip("mujoco_warp")
        import warp as wp

        from robokit.sim import NeuralConfig, build_sim

        mjm = mujoco.MjModel.from_xml_string(XML)
        layout = sim.Layout.build(mjm)
        model = sim.NeuralDynamics(layout, control=2, hidden=(16,), dt=0.02, dtype=torch.float32)
        with torch.no_grad():
            model.out_norm.mean.copy_(
                0.1 * torch.randn(layout.increment_dim, generator=torch.Generator().manual_seed(0))
            )
        a, b = (build_sim(mjm, NeuralConfig(model), 3, substeps=4) for _ in range(2))
        with torch.cuda.stream(torch.cuda.default_stream()):  # a task's settling probe: no graph captures this stream
            a.step()
        with torch.cuda.stream(wp.stream_to_torch(b.stream)):
            b.step()
        torch.testing.assert_close(a.data.torch.qpos, b.data.torch.qpos)

    def test_replay_windows_stop_at_cuts(self):
        from robokit.helpers.rl.supermimic import Replay

        replay = Replay(6, 1, {"t": ((), torch.float32), "cut": ((), torch.bool)}, device="cpu")
        for t in range(8):
            replay.add({"t": torch.tensor([float(t)]), "cut": torch.tensor([t == 4])})
        w = replay.windows(200, 3)
        assert set(w["t"][:, 0].tolist()) <= {2.0, 3.0, 4.0, 5.0}  # rows 2 to 7 remain, 3 steps fit from 2 to 5
        torch.testing.assert_close(w["t"][:, 1:] - w["t"][:, :-1], torch.ones(200, 2))
        expected = (w["t"] <= 4.0) | (w["t"][:, :1] > 4.0)  # the steps after step 4's cut are masked
        torch.testing.assert_close(w["mask"], expected.float())
        torch.testing.assert_close(Replay.build(replay.ordered()).ordered()["t"][:, 0], torch.arange(2.0, 8.0))
