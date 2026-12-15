"""Simulation terms on hand-built `SimContext` values: residuals agree with costs, references follow each world."""

from typing import Any, Callable, Dict, Optional

import numpy as np
import pytest
import warp as wp

from robokit.costs.simulation import (
    AlignCost,
    ContactCost,
    ControlCost,
    GraspCost,
    PinchCost,
    SensorCost,
    SimContext,
    StateCost,
    SupportCost,
)


def _context(world_steps: Optional[list] = None, contacts: Optional[list] = None) -> Dict[Any, Any]:
    """Four worlds, two per instance, at step 1 of a rollout started at sim step 1; no contacts unless given."""
    rng = np.random.default_rng(0)
    sensordata = rng.uniform(-1.0, 1.0, (4, 10)).astype(np.float32)
    sensordata[:, 6:] /= np.linalg.norm(sensordata[:, 6:], axis=1, keepdims=True)  # a quaternion sensor
    qpos = rng.uniform(-0.5, 0.5, (4, 6)).astype(np.float32)
    qpos[:, 2:] /= np.linalg.norm(qpos[:, 2:], axis=1, keepdims=True)  # hinge, slide, then a ball joint
    rotation = np.tile(np.float32([1, 0, 0, 0]), (4, 3, 1))
    rotation[:, 2] = [0.5**0.5, 0, 0, 0.5**0.5]  # 90 degrees about z
    count, contacts = len(contacts or []), contacts or [(0, [0, 0], 1.0, [0.0, 0.0, 0.0], np.eye(3))]
    context = {
        SimContext.CLOCK: wp.array([1, 1, 3], dtype=int),
        SimContext.NUM_INSTANCES: 2,
        SimContext.WORLDS_PER_INSTANCE: 2,
        SimContext.SENSORDATA: wp.array(sensordata, dtype=float),
        SimContext.SENSORS: [("origin", 0, 3), ("tip", 3, 3), ("quat", 6, 4)],
        SimContext.CTRL: wp.array(rng.uniform(-1.0, 1.0, (4, 2)).astype(np.float32), dtype=float),
        SimContext.QPOS: wp.array(qpos, dtype=float),
        SimContext.QVEL: wp.array(rng.uniform(-1.0, 1.0, (4, 5)).astype(np.float32), dtype=float),
        SimContext.JOINTS: tuple(wp.array(x, dtype=int) for x in ([3, 2, 1], [0, 1, 2], [0, 1, 2])),
        SimContext.BODIES: ["world", "hand", "box"],
        SimContext.BODY_POSITION: wp.array(rng.uniform(-0.3, 0.3, (4, 3, 3)).astype(np.float32), dtype=wp.vec3),
        SimContext.BODY_ROTATION: wp.array(rotation, dtype=wp.quat),
        SimContext.GEOMS: ["floor", "finger_0", "finger_1", "box"],
        SimContext.CONTACTS: (
            wp.array([count], dtype=int),
            wp.array([c[0] for c in contacts], dtype=int),
            wp.array([c[1] for c in contacts], dtype=wp.vec2i),
            wp.array([c[2] for c in contacts], dtype=float),
            wp.array([c[3] for c in contacts], dtype=wp.vec3),
            wp.array(np.array([c[4] for c in contacts], dtype=np.float32), dtype=wp.mat33),
        ),
    }
    if world_steps is not None:
        context[SimContext.WORLD_STEPS] = wp.array(world_steps, dtype=wp.vec2i)
    return context


_REFERENCE = np.random.default_rng(1).uniform(-1.0, 1.0, (2, 3, 10)).astype(np.float32)
_REFERENCE[..., 6:] /= np.linalg.norm(_REFERENCE[..., 6:], axis=-1, keepdims=True)
_QPOS_REFERENCE = np.concatenate([np.zeros((2, 3, 2)), np.tile([1.0, 0, 0, 0], (2, 3, 1))], -1)
_TERMS: Dict[str, Callable[[], Any]] = {
    "align": lambda: AlignCost("origin", "tip", _REFERENCE[0, :, :3], 2.0, components=(0, 1, 2)),
    "align_frozen": lambda: AlignCost("origin", "tip", _REFERENCE[..., 3:6], 1.0, freeze_reference=True),
    "control": lambda: ControlCost([0.5, 2.0], _REFERENCE[..., :2]),
    "control_norm": lambda: ControlCost(2.0, _REFERENCE[..., :2], norm=True),
    "grasp": lambda: GraspCost("hand", "box", _REFERENCE[0, :, :3] * 0.1, np.full(3, 1.5), tolerance=0.01),
    "grasp_world": lambda: GraspCost(1, 2, _REFERENCE[..., :3] * 0.1, np.ones((2, 3)), object_frame=False),
    "sensor": lambda: SensorCost(_REFERENCE, {"origin": 1.0, "tip": [1.0, 2.0, 0.5]}),
    "sensor_norm": lambda: SensorCost(_REFERENCE, {"origin": 1.0, "tip": 0.5}, norm=True, relative="origin"),
    "sensor_hinge": lambda: SensorCost(_REFERENCE, {"tip": 1.0}, hinge=0.2, freeze_reference=True),
    "sensor_angle": lambda: SensorCost(_REFERENCE, {"origin": 1.0}, residual="angle"),
    "sensor_quaternion": lambda: SensorCost(_REFERENCE, {"quat": 3.0}, residual="quaternion"),
    "sensor_yaw": lambda: SensorCost(_REFERENCE, {"quat": 3.0}, residual="yaw_unwrapped"),
    "sensor_heading": lambda: SensorCost(_REFERENCE, {"origin": 1.0}, residual="heading"),
    "state": lambda: StateCost(_QPOS_REFERENCE, _REFERENCE[..., :5] * 0, np.ones(5), vel_weight=0.5),
    "state_squared": lambda: StateCost(_QPOS_REFERENCE, np.zeros((3, 5)), np.ones((3, 5)) * 2.0, squared=True),
    "state_tolerance": lambda: StateCost(_QPOS_REFERENCE, np.zeros((3, 5)), np.ones(5), pose_tolerance=0.1),
}


def _evaluate(term: Any, context: Dict[Any, Any]) -> tuple:
    """Each world's residual rows, written at an offset into a wider buffer, and its cost."""
    term.resolve(None, context)
    residual = wp.zeros((4, term.residual_dim + 2), dtype=float)
    term.compute_weighted_residual(None, out_residual=residual, row_offset=1)
    cost = wp.zeros(4, dtype=float)
    term.compute_weighted_cost(None, out_cost=cost)
    return residual.numpy(), cost.numpy()


class TestSimulationCosts:
    @pytest.fixture(autouse=True)
    def init_warp(self):
        wp.init()

    @pytest.mark.parametrize("world_steps", [None, [(1, 0), (1, 1), (0, 1), (0, 5)]])
    @pytest.mark.parametrize("name", list(_TERMS))
    def test_residuals_agree_with_costs(self, name: str, world_steps: Optional[list]):
        """`ILQROptimizer` reads the residuals and `SimMPC` the costs, so `0.5 |r|^2` must equal the cost."""
        residual, cost = _evaluate(_TERMS[name](), _context(world_steps))
        assert residual[:, 0].tolist() == [0.0] * 4
        assert residual[:, -1].tolist() == [0.0] * 4
        np.testing.assert_allclose(0.5 * np.square(residual).sum(-1), cost, rtol=1e-5, atol=1e-6)
        assert cost.max() > 0

    @pytest.mark.regression("#654")
    def test_references_per_seed_are_read_in_place(self):
        """A reference with a row per seed serves that seed's consecutive worlds, and later writes to it count."""
        context = {**_context(), SimContext.NUM_INSTANCES: 4, SimContext.WORLDS_PER_INSTANCE: 1}  # a world each
        sensordata, ref = context[SimContext.SENSORDATA].numpy(), wp.zeros((2, 3, 10), dtype=float)  # 2 seeds
        term = SensorCost(ref, {"origin": 1.0})
        term.resolve(None, context)
        ref.assign(np.repeat(sensordata[[0, 2], None], 3, axis=1))  # each seed's reference: its first world's
        cost = wp.zeros(4, dtype=float)
        term.compute_weighted_cost(None, out_cost=cost)
        assert (cost.numpy() == 0).tolist() == [True, False, True, False]

    def test_contact_scores_reset_each_step(self):
        """Pinch, support and contact scores accumulate per step only; a repeated step scores the same."""
        down = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        contacts = [(w, pair, 0.0, [0.02 * w, 0.0, 0.0], down) for w in range(3) for pair in ([1, 3], [3, 2])]
        context = _context(contacts=contacts)
        pinch = PinchCost([("finger_0", "finger_1", "box", "origin", "tip")], weight=2.0)
        support = SupportCost("box", ["finger_0", "finger_1"], 2, 3.0)
        contact = ContactCost(["finger_0"], np.zeros((2, 1, 1, 2)), np.full((2, 1, 1), 0.03), weight=1.0, penalty=0.5)
        sensordata = context[SimContext.SENSORDATA].numpy()
        for term in (pinch, support, contact):
            term.resolve(None, context)
            costs = []
            for _ in range(2):
                out = wp.zeros(4, dtype=float)
                term.compute_weighted_cost(None, out_cost=out)
                costs.append(out.numpy())
            np.testing.assert_allclose(costs[1], costs[0], rtol=1e-6)
            if term is pinch:  # opposed normals; the fourth world has no contact and scores 1 per pinch
                aligned = (sensordata[:3, :3] * sensordata[:3, 3:6]).sum(-1)
                np.testing.assert_allclose(costs[0], 2.0 * np.r_[(2 * aligned + 2) / 6, 1.0], rtol=1e-5)
            elif term is support:
                np.testing.assert_allclose(costs[0], [0.0, 0.0, 0.0, 6.0])
            else:  # inside the 3 cm disc at x = 0 and 0.02, outside at 0.04; touching outside allowed discs costs 0.5
                np.testing.assert_allclose(costs[0], [-0.5, -0.5, 0.5, 0.0], rtol=1e-6)
