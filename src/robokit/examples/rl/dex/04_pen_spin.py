# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "robokit[mjwarp,physx,ovrtx,pt-cu126]", "mujoco-warp>=4.0.1", "opencv-python-headless",
# ]
#
# [tool.uv]  # ovrtx needs CUPTI 12.8, not torch cu126's 12.6, or Warp's graphs crash (as in pyproject.toml)
# override-dependencies = ["nvidia-cuda-cupti-cu12==12.8.90"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
"""HandSpin's pen spin on any hand (`--hand`) and physics backend (`--physics`) by PPO, and Sharpa's RGB student.

Usage:
    uv run src/robokit/examples/rl/dex/04_pen_spin.py library --out runs/library.pt
    uv run src/robokit/examples/rl/dex/04_pen_spin.py train --library runs/library.pt --out runs/pen
    uv run src/robokit/examples/rl/dex/04_pen_spin.py library --hand leap --out runs/leap.pt  # `end_effectors.NAMES`
    uv run src/robokit/examples/rl/dex/04_pen_spin.py train --hand leap --library runs/leap.pt --out runs/l --budget 600
    uv run src/robokit/examples/rl/dex/04_pen_spin.py distill --teacher runs/pen/model_500.pt --out runs/rgb \
        --hifi <wave_01/sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity/right_sharpa_wave.usda>
"""

import json
import math
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import tyro
from torch.optim.adam import Adam
from typing_extensions import Annotated  # Python 3.8's `typing` has none, and the test imports this

from robokit.assets import RUNS_DIR
from robokit.env import Build, Env
from robokit.helpers.rl import ppo, presets
from robokit.sim import SimDriver
from robokit.tasks.dex.pen_spin import (
    HAND,
    PEN_RIG,
    PEN_SPIN,
    PEN_SPIN_PHYSX,
    PENS,
    PenSpinConfig,
    Rig,
    Spin,
    build_scene,
)
from robokit.xform.warp.torch_wrappers import matrix_to_quaternion, quaternion_multiply, quaternion_to_matrix


TRAIN = PenSpinConfig(num_envs=8192)
GENERATE = PenSpinConfig(num_envs=4096, seed=7)  # the library generator's seed


def rotate(rot: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (rot @ v[..., None])[..., 0]


@dataclass
class Config:
    out: str
    """Directory of the log, the checkpoints and the config."""
    hand: str = "sharpa"
    """The hand, one of `robokit.assets.robots.end_effectors.NAMES`; `--library` must be its."""
    task: Annotated[PenSpinConfig, tyro.conf.OmitArgPrefixes] = TRAIN
    """The task (`--library`, `--num-envs`, `--randomization-strength`, ...)."""
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    learner: ppo.PPOConfig = presets.pen_spin
    max_noise_std: float = 0.0
    """A cap on the learned action std, applied after every update (0: none)."""
    action_mean_bound: float = 0.0
    """The action-mean bound: the loss coef * mean(relu(|mu| - 1)^2) (0: none)."""
    iterations: int = 500
    budget: float = 0.0
    """Also stop after this many seconds from the built env (0: `iterations` only); the last row is the score."""
    log_every: int = 10
    save_every: int = 100


def train(cfg: Config):
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.task.seed)
    scene = Build(build_scene, task=cfg.task, hand=cfg.hand)
    physics = PEN_SPIN_PHYSX.physics if cfg.physics == "physx" else cfg.physics  # PhysX: the task's tuned settings
    env = Env(replace(PEN_SPIN, num_envs=cfg.task.num_envs, scene=scene, physics=physics))
    spin = env.component(Spin)
    log = (out / "log.jsonl").open("a")
    start = time.time()

    def report(it: int, reward: float):
        stats = spin.stats()
        row = {"it": it, "time": round(time.time() - start, 1), "steps": it * env.num_envs * cfg.learner.horizon}
        row.update({"steps/s": round(row["steps"] / row["time"])}, reward=reward, **stats)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)

    bound = cfg.action_mean_bound
    extra = (lambda mean, batch: bound * (mean.abs() - 1).clamp(min=0).square().mean()) if bound else None
    learner = ppo.PPO(env, cfg.learner, extra_loss=extra)
    spin.length = torch.randint_like(spin.length, spin.max_steps)  # staggered starts
    spin.goal_start = spin.length - spin.length % spin.goal_steps
    learner.env, learner.obs = env, env.get_observation()
    for it in range(1, cfg.iterations + 1):
        learner.update(env)
        if cfg.max_noise_std:
            with torch.no_grad():
                learner.actor.distribution.std_param.clamp_(max=cfg.max_noise_std)
        last = it == cfg.iterations or 0 < cfg.budget <= time.time() - start
        if it % cfg.log_every == 0 or last:
            report(it, float(learner.reward))
        if it % cfg.save_every == 0 or last:
            torch.save({"actor": learner.actor.state_dict(), "it": it}, out / f"model_{it}.pt")
        if last:
            break


@dataclass
class LibraryConfig:
    out: str
    """The reset library file to write."""
    hand: str = "sharpa"
    """The hand, one of `robokit.assets.robots.end_effectors.NAMES`."""
    task: Annotated[PenSpinConfig, tyro.conf.OmitArgPrefixes] = GENERATE
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    rounds: int = 10
    size: int = 16384
    families: tuple = (0.6, 0.4)
    """Shares of the cradle and between starts (the pinch, pinned, weave and tips starts are not here)."""
    hold_s: float = 0.6
    settle_s: float = 1.0
    snapshot_s: float = 0.05
    first_snapshot_s: float = 0.1
    clearance: float = 0.004
    """The pen's drop height over the hand's support model (m)."""


def library(cfg: LibraryConfig):
    """The v1 pen reset library: pens dropped on sampled postures, balanced."""
    c, g = cfg.task, torch.Generator(device=cfg.task.device).manual_seed(cfg.task.seed)
    scene = Build(build_scene, task=c, hand=cfg.hand)  # the hand and the pen alone, which this places by hand
    physics = PEN_SPIN_PHYSX.physics if cfg.physics == "physx" else cfg.physics
    only = replace(PEN_RIG, num_envs=c.num_envs, scene=scene, physics=physics)
    rig = Env(only).component(Rig)
    n, dev, pen, model, sharpa = c.num_envs, torch.device(c.device), PENS[c.pen], rig.hand, cfg.hand == "sharpa"
    sim, driver, m = rig.sim, SimDriver(rig.sim, model.joint_names), rig.sim.mjm
    length, radius = pen["length"], pen["radius"]
    joints = [m.joint(name).id for name in model.joint_names]
    lower, upper = torch.tensor(m.jnt_range[joints], dtype=torch.float32, device=dev).unbind(-1)
    link_pos = lambda names: sim.data.torch.xpos[:, [m.body(name).id for name in names]]  # the last substep's start
    root_pos = torch.tensor([0.0, 0.0, HAND.mount_height], device=dev).repeat(n, 1)
    root_wxyz = torch.tensor(HAND.mount_wxyz(c.mount), device=dev).expand(n, 4)
    rot = quaternion_to_matrix(root_wxyz)
    chains = [[f"right_{f}_{p}" for p in ("PP", "MP", "DP", "fingertip")] for f in HAND.fingers]
    chains.append(["right_thumb_MC", "right_thumb_PP", "right_thumb_DP", "right_thumb_fingertip"])
    chains = chains if sharpa else []  # another hand: its collision geoms' balls (below)
    radii = [(0.011, 0.0093, 0.0075)] * 4 + [(0.016, 0.012, 0.009)]  # the support model's segment radii
    geoms = [k for k in range(m.ngeom) if m.geom_bodyid[k] != rig.pen and (m.geom_contype[k] or m.geom_conaffinity[k])]
    group = torch.tensor(model.link_group, device=dev)
    u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(n, *shape, generator=g, device=dev)
    rows, records = torch.arange(n, device=dev), []
    park = (root_pos + torch.tensor([0.0, 0.0, 2.0], device=dev), torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, 4))
    j = {name: k for k, name in enumerate(model.joint_names)}
    if sharpa:
        fe, aa, pip, dip = ([j[f"right_{f}_{x}"] for f in HAND.fingers] for x in ("MCP_FE", "MCP_AA", "PIP", "DIP"))
    zero = torch.zeros(n, 3, device=dev)
    for round_id in range(cfg.rounds):
        # postures: every finger cradles, the thumb hovers (70%) or swings away; between starts spread a pair
        between = torch.multinomial(torch.tensor(cfg.families, device=dev), n, True, generator=g) == 1
        first = torch.multinomial(torch.tensor([0.5, 0.3, 0.2], device=dev), n, True, generator=g)
        q = torch.tensor(model.nominal_q, device=dev).repeat(n, 1)
        if sharpa:
            q[:, fe], q[:, aa] = u(0.10, 0.70, 4), u(-0.12, 0.12, 4)
            q[:, pip], q[:, dip] = u(0.7, 1.3, 4), u(0.2, 0.6, 4)
            q[:, j["right_pinky_CMC"]] = u(0.0, 0.2)
            away = torch.rand(n, generator=g, device=dev) < 0.3
            hover = torch.stack((u(0.6, 1.1), u(-0.15, 0.15), u(0.3, 0.7), u(-0.1, 0.1), u(0.2, 0.6)), -1)
            swung = torch.stack((u(-0.17, 0.05), u(-0.349, -0.20), u(0.0, 0.3), u(-0.1, 0.1), u(0.0, 0.3)), -1)
            q[:, :5] = torch.where(away[:, None], swung, hover)
            fe_t, aa_t, pip_t, dip_t = (torch.tensor(x, device=dev) for x in (fe, aa, pip, dip))
            spread, flat = u(0.10, 0.26, 2), torch.stack((u(0.0, 0.5, 2), u(0.3, 1.0, 2), u(0.1, 0.5, 2)), -1)
            for side, finger in enumerate((first, first + 1)):
                q[rows, aa_t[finger]] = torch.where(between, (2 * side - 1) * spread[:, side], q[rows, aa_t[finger]])
                for k, columns in enumerate((fe_t, pip_t, dip_t)):
                    q[rows, columns[finger]] = torch.where(between, flat[:, side, k], q[rows, columns[finger]])
            curled = torch.rand(n, generator=g, device=dev) < 0.5
            for f in range(4):
                other = between & curled & (first != f) & (first + 1 != f)
                q[:, fe[f]] = torch.where(other, u(0.5, 1.2), q[:, fe[f]])
                q[:, pip[f]] = torch.where(other, u(1.0, 1.5), q[:, pip[f]])
            q = q.clamp(lower, upper)
            target, squeeze = q.clone(), 0.03 * torch.rand(n, generator=g, device=dev)
            for finger, sign in ((first, -1.0), (first + 1, 1.0)):  # between: squeeze the pair, flex a little less
                target[rows, aa_t[finger]] += between.float() * sign * squeeze
                target[rows, fe_t[finger]] -= between.float() * 0.05
            target = target.clamp(lower, upper)
        else:  # another hand: its cradle jittered, every start a cradle
            between, q = torch.zeros_like(between), (q + u(-0.15, 0.15, len(joints))).clamp(lower, upper)
            target = q.clone()
        everyone = torch.ones(n, dtype=torch.bool, device=dev)
        rig.place(everyone, root_wxyz, q, 0 * q, *park, torch.zeros(n, 6, device=dev))
        driver.send_command(target)
        for _ in range(2):  # the fingers settle with the pen parked away
            sim.step()
        inv = rot.transpose(-1, -2)
        capsules = []
        for chain, rr in zip(chains, radii):
            points = rotate(inv[:, None], link_pos(chain) - root_pos[:, None])
            capsules += [(points[:, k], points[:, k + 1], rr[k]) for k in range(3)]
        if not sharpa:  # another hand's collision geoms, each a ball of its bounding radius
            balls = rotate(inv[:, None], sim.data.torch.geom_xpos[:, geoms] - root_pos[:, None])
            capsules += [(balls[:, k], balls[:, k], float(m.geom_rbound[geom])) for k, geom in enumerate(geoms)]
        # placement in the palm frame: cradle anywhere over the MCP crease, between along the pair's bisector
        theta, tilt = 2 * math.pi * u(0, 1), math.radians(5.0) * torch.randn(n, generator=g, device=dev)
        center = torch.stack((u(-0.02, 0.02), u(0.08, 0.13)), -1)
        if sharpa:
            pp = rotate(inv[:, None], link_pos([f"right_{f}_PP" for f in HAND.fingers]) - root_pos[:, None])
            gap = 0.5 * (pp[rows, first] + pp[rows, first + 1])[:, 1:] + torch.stack((zero[:, 0], u(0.025, 0.055)), -1)
            center = torch.where(between[:, None], gap, center)
        theta = torch.where(
            between, 0.5 * math.pi + math.radians(20.0) * torch.randn(n, generator=g, device=dev), theta
        )
        tilt = torch.where(between, math.radians(8.0) * torch.randn(n, generator=g, device=dev), tilt)
        d = torch.stack((tilt.sin(), tilt.cos() * theta.cos(), tilt.cos() * theta.sin()), -1)
        s = torch.linspace(-0.5 * length, 0.5 * length, 25, device=dev)
        points = torch.cat((zero[:, :1], center), -1)[:, None] + s[:, None] * d[:, None]  # (n, 25, 3)
        yz = points[..., 1:]
        on_palm = (yz[..., 0] >= -0.042) & (yz[..., 0] <= 0.044) & (yz[..., 1] >= 0.0) & (yz[..., 1] <= 0.09)
        support = torch.where(on_palm, 0.021 if sharpa else -torch.inf, -torch.inf)  # the palm, every capsule under it
        for a, b, rr in capsules:
            ab = (b - a)[:, None, 1:]
            t = (((yz - a[:, None, 1:]) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-9)).clamp(0, 1)
            closest = a[:, None] + t[..., None] * (b - a)[:, None]
            lateral = (yz - closest[..., 1:]).norm(dim=-1)
            top = closest[..., 0] + (rr**2 - lateral.square()).clamp(min=0).sqrt()
            support = torch.where(lateral <= rr, torch.maximum(support, top), support)
        height = (support + radius + cfg.clearance - s * d[:, None, 0]).amax(-1)
        center = torch.cat((height[:, None], center), -1)
        helper = torch.where(
            d[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 1.0, 0], device=dev)
        )
        x_axis = torch.nn.functional.normalize(helper - (helper * d).sum(-1, keepdim=True) * d, dim=-1)
        palm_wxyz = matrix_to_quaternion(torch.stack((x_axis, torch.linalg.cross(d, x_axis), d), -1))
        pen_pos, pen_wxyz = root_pos + rotate(rot, center), quaternion_multiply(root_wxyz, palm_wxyz)
        q, qd, *_ = rig.pen_state()
        rig.place(everyone, root_wxyz, q, qd, pen_pos, pen_wxyz, torch.zeros(n, 6, device=dev))
        for _ in range(round(cfg.hold_s / 0.05)):
            sim.step()
        every, start = round(cfg.snapshot_s / 0.05), round(cfg.first_snapshot_s / 0.05)
        for step in range(1, round(cfg.settle_s / 0.05) + 1):
            sim.step()
            per_link = rig.pen_contacts()  # (n, physics steps, links)
            peak = torch.zeros(n, per_link.shape[1], 6, device=dev).index_add_(2, group, per_link).amax(1)
            if step < start or step % every:
                continue
            q, qd, body_pos, body_wxyz, body_vel = rig.pen_state()
            near = (body_pos - root_pos).norm(dim=-1) < 0.3
            pos = rotate(inv, body_pos - root_pos)
            wxyz = quaternion_multiply(torch.cat((root_wxyz[:, :1], -root_wxyz[:, 1:]), -1), body_wxyz)
            vel = torch.cat((rotate(inv, body_vel[:, :3]), rotate(inv, body_vel[:, 3:])), -1)
            keep = (peak.sum(-1) > 1e-4) & near
            record = {"q": q, "qd": qd, "target": target, "pos": pos,
                      "quat": wxyz[:, [1, 2, 3, 0]], "vel": vel, "force": peak.sum(-1), "group_force": peak,
                      "family": 2 * between.long(), "pair": first}  # fmt: skip
            records.append({k: v[keep].cpu() for k, v in record.items()})
        print(f"round {round_id + 1}/{cfg.rounds}: {sum(len(r['q']) for r in records)} candidates", flush=True)
    data = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    half_turn_xyzw = torch.tensor([1.0, 0.0, 0.0, 0.0])  #: the ends relabelled, the same start with theta + pi
    flipped_wxyz = quaternion_multiply(
        data["quat"][:, [3, 0, 1, 2]], half_turn_xyzw[[3, 0, 1, 2]].expand(len(data["quat"]), 4).clone()
    )
    data = {k: torch.cat((v, flipped_wxyz[:, [1, 2, 3, 0]] if k == "quat" else v)) for k, v in data.items()}
    axis = quaternion_to_matrix(data["quat"][:, [3, 0, 1, 2]])[..., 2]
    theta, tilt = torch.atan2(axis[:, 2], axis[:, 1]), torch.asin(axis[:, 0].abs().clamp(max=1))
    speed, spin = data["vel"][:, :3].norm(dim=-1), data["vel"][:, 3:].norm(dim=-1)
    contacts = data["group_force"] > 1e-4
    width = 2 * math.pi / 16
    yaw_bin = (torch.remainder(theta + 0.5 * width, 2 * math.pi) / width).floor().long() % 16
    settled = (speed < 0.01) & (spin < 0.3) & (tilt < math.radians(20.0))
    x, y, z = data["pos"].unbind(-1)
    valid = (x >= 0.005) & (x <= 0.12) & (y >= -0.06) & (y <= 0.07) & (z >= 0.02) & (z <= 0.16)
    valid &= (
        (tilt <= math.radians(45.0)) & (speed <= 0.3) & (spin <= 10.0) & (data["force"] > 1e-4) & (data["force"] <= 3.0)
    )
    valid &= contacts.sum(-1) >= 1
    across = torch.minimum(theta.abs(), (theta.abs() - math.pi).abs())
    canonical = (data["family"] == 0) & settled & (across <= math.radians(20.0)) & ~contacts[:, 4]
    rest = (0.0, 0.095)  # the cradle's pen centre: Sharpa's, or another hand's canonical pens' median
    if not sharpa:
        rest = data["pos"][canonical & valid, 1:].median(0).values.tolist()
    canonical &= torch.hypot(y - rest[0], z - rest[1]) <= 0.015
    canonical &= valid
    generator = torch.Generator().manual_seed(0)
    ids = torch.nonzero(valid)[:, 0]
    keys = data["family"][ids] * 100 + yaw_bin[ids]
    groups = [torch.nonzero(keys == k)[:, 0] for k in keys.unique()]
    groups = sorted((grp[torch.randperm(len(grp), generator=generator)] for grp in groups), key=len)
    chosen, left = [], cfg.size
    while groups:  # an equal quota per (family, yaw bin); what a small cell leaves goes to the others
        take = groups.pop(0)[: left // (len(groups) + 1)]
        chosen.append(take)
        left -= len(take)
    chosen = ids[torch.cat(chosen)]
    chosen = chosen[torch.randperm(len(chosen), generator=generator)]
    out = {"quaternion_order": "xyzw", "object": c.pen, "mount": c.mount, "mount_pitch": dict(HAND.mount_pitch)[c.mount],
           "hand": cfg.hand,
           "q": data["q"][chosen], "qd": data["qd"][chosen], "q_target": data["target"][chosen],
           "pen_pos": data["pos"][chosen], "pen_quat": data["quat"][chosen], "pen_vel": data["vel"][chosen],
           "theta": theta[chosen], "yaw_bin": yaw_bin[chosen], "tilt": tilt[chosen], "family": data["family"][chosen],
           "settled": settled[chosen], "canonical": canonical[chosen],
           "rest_center": data["pos"][chosen][canonical[chosen]].mean(0)}  # fmt: skip
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cfg.out)
    print(
        f"{len(data['q'])} candidates, {int(valid.sum())} valid, {len(chosen)} chosen, {int(canonical[chosen].sum())} canonical"
    )


Rgb = Tuple[float, float, float]


@dataclass(frozen=True)
class Look:
    """The real scene at distill's defaults: colours in sRGB 0-255, lengths in m, the palm frame's axes."""

    hifi_gain: Tuple[Tuple[str, Rgb], ...] = (
        ("Metal_hand", (0.58, 0.64, 0.62)), ("Metal_001", (0.675, 0.705, 0.675)), ("Metal_002", (0.90, 0.94, 0.92)),
        ("Gray002", (0.60, 0.64, 0.59)), ("distal_shell", (0.86, 0.92, 0.99)), ("thumb_hinge", (0.98, 1.04, 0.99)),
        ("middle_pad", (0.66, 0.69, 0.63)), ("proximal_pad", (0.97, 1.00, 0.90)), ("finger_inlay", (0.74, 0.80, 0.76)),
    )  # fmt: skip
    """Factors on the high-fidelity model's base colours (linear)."""
    hifi_roughness: Tuple[Tuple[str, float], ...] = (
        ("Metal_hand", 0.55), ("Metal_001", 0.34), ("thumb_hinge", 0.46), ("distal_shell", 0.233), ("finger_inlay", 0.67),
    )  # fmt: skip
    hifi_metallic: Tuple[Tuple[str, float], ...] = (
        ("Metal_hand", 0.77), ("distal_shell", 0.99), ("finger_inlay", 0.14), ("Metal_001", 0.82), ("thumb_hinge", 0.55),
    )  # fmt: skip
    tip_tint: Rgb = (0.47, 0.49, 0.47)
    thumb_tint: Rgb = (0.43, 0.49, 0.44)
    fixture: Tuple[Tuple[str, Rgb, float, float], ...] = (
        ("steel", (158.0, 163.0, 157.0), 0.5, 0.4), ("print", (163.0, 167.0, 158.0), 0.6, 0.0),
        ("black", (52.0, 52.0, 54.0), 0.5, 0.0), ("white", (230.0, 230.0, 228.0), 0.5, 0.0),
    )  # fmt: skip
    """Material name, colour, roughness, metallic of what the camera sees behind the wrist."""
    ground: Tuple[Tuple[str, Rgb, float], ...] = (
        ("bare", (86.0, 89.0, 80.0), 0.5), ("rim", (30.0, 31.0, 30.0), 0.5), ("plate", (68.0, 70.0, 68.0), 0.4),
        ("arm", (152.0, 156.0, 149.0), 0.4),
    )  # fmt: skip
    cloth_rgb: Rgb = (132.0, 135.0, 115.0)
    pen_rgb: Rgb = (138.0, 143.0, 134.0)
    pen_fill: Tuple[Tuple[str, Tuple[float, float, float], float], ...] = (
        ("pen_fill", (0.23, 0.972, -0.055), 865.0), ("pen_wall_fill", (-0.70, 0.48, 0.53), 200.0),
    )  # fmt: skip
    """Distant lights on the pens only: direction toward the source, intensity."""
    tape: Tuple[int, int] = (1, 2)
    """Turns of black tape at the pen's +z end and at its -z end, 18 mm wide, 8 mm apart."""
    spacing: float = 3.0
    """The worlds' spacing (m): every world's lights reach its neighbours."""
    t_flange_palm: Tuple[Tuple[float, ...], ...] = (
        (0.99999388, -0.00339129, -0.00085707, 0.00070370), (0.00338212, 0.99993926, -0.01049016, -0.00010239),
        (0.00089259, 0.01048720, 0.99994461, 0.02967498), (0.0, 0.0, 0.0, 1.0),
    )  # fmt: skip
    aruco: Tuple[Tuple[int, ...], ...] = ((1, 1, 1, 1), (1, 0, 0, 1), (1, 0, 0, 1), (0, 0, 0, 1))
    """The 4x4_50 id 10 marker's cells, rows from the paddle's outer end."""
    box: Tuple[int, int, int, int] = (320, 0, 960, 720)
    """The student's crop of the 1280 x 720 frame (x0, y0, width, height), resized to 192 x 144."""


LOOK = Look()


def camera_data() -> Dict[str, Any]:
    """The GWGQ camera (`K`, `T_palm_cam`), the table plane in its frame and its response field."""
    return json.loads(Path(__file__).with_name("pen_spin_camera.json").read_text())


def linear(rgb: Any) -> np.ndarray:
    """sRGB (0-255) to linear (0-1)."""
    c = np.asarray(rgb, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def view() -> Dict[str, Any]:
    """The crop's `K`, the centred `render` cut at `origin`, and its `tile` robokit renders (aperture `offset`).

    Returns:
        tile: The part of the full image rendered: from an even column and row (DLSS traces every second pixel).
        cut: Where the crop lies in the tile.
    """
    data, (x0, y0, width, _) = camera_data(), LOOK.box
    K, s = np.array(data["K"], dtype=float), 192 / width
    K[0, 0], K[1, 1] = K[0, 0] * s, K[1, 1] * s
    K[0, 2], K[1, 2] = (K[0, 2] - x0 + 0.5) * s - 0.5, (K[1, 2] - y0 + 0.5) * s - 0.5
    render, origin = [], []
    for centre, size in ((K[0, 2] + 0.5, 192), (K[1, 2] + 0.5, 144)):  # the principal point at the centre
        best = None
        lo = 2 * int(np.ceil(max(centre, size - centre)))
        for n in range(lo, lo + 4):
            start = n / 2 - centre
            first = int(round(start))
            if first >= 0 and first + size <= n and (best is None or abs(start - first) < abs(best[2]) - 1e-9):
                best = (n, first, start - first)
        render.append(best[0])  # pyright: ignore[reportOptionalSubscript]
        origin.append(best[1])  # pyright: ignore[reportOptionalSubscript]
    start = [o - o % 2 for o in origin]
    tile = (render[0] - start[0], render[1] - start[1])
    offset = (
        (tile[0] / 2 - (render[0] / 2 - start[0])) / tile[0],
        ((render[1] / 2 - start[1]) - tile[1] / 2) / tile[0],
    )
    cut = (origin[0] - start[0], origin[1] - start[1])
    return {"K": K, "render": tuple(render), "origin": tuple(origin), "tile": tile, "cut": cut, "offset": offset}


def _rotation(wxyz: Sequence[float]) -> np.ndarray:
    from robokit.xform.numpy import quaternion_to_matrix

    return np.asarray(quaternion_to_matrix(np.asarray(wxyz, dtype=float)))


def _xyzw_to(direction: Any) -> Tuple[float, float, float, float]:
    """The xyzw quaternion of the smallest rotation that turns +z onto `direction`."""
    n = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    axis = np.cross((0.0, 0.0, 1.0), n)
    s, c = np.linalg.norm(axis), float(n[2])
    if s < 1e-12:
        return (0.0, 0.0, 0.0, 1.0) if c > 0 else (1.0, 0.0, 0.0, 0.0)
    half = 0.5 * np.arctan2(s, c)
    x, y, z = axis / s * np.sin(half)
    return (float(x), float(y), float(z), float(np.cos(half)))


def ground(mount: str) -> Dict[str, Any]:
    """The table plane's pose in a world (`pos`, `xyzw`) and the arm base on it (`base`, `forward`), at the mount."""
    data, palm = camera_data(), (0.0, 0.0, HAND.mount_height)
    T = np.asarray(data["T_palm_cam"], dtype=float)
    normal = T[:3, :3] @ np.asarray(data["table_normal"])
    d = data["table_d"] - float(np.asarray(data["table_normal"]) @ np.linalg.inv(T)[:3, 3])
    rot = _rotation(HAND.mount_wxyz(mount))
    up = rot @ normal
    pos, xyzw = np.asarray(palm) + d * up, _xyzw_to(up)
    plane = _rotation((xyzw[3], *xyzw[:3]))
    base = plane.T @ (np.asarray(palm) + rot @ np.array((-0.184, 0.002, -0.460)) - pos)
    forward = (plane.T @ rot @ (0.0, 0.0, 1.0))[:2]
    return {"pos": pos, "xyzw": xyzw, "base": base[:2], "forward": forward / np.linalg.norm(forward)}


def textures(cache: Path) -> Dict[str, Any]:
    """The cloth texture (`cloth`, its linear mean `mean`) and the dome's room (`room`), written once to `cache`."""
    import cv2  # pyright: ignore[reportMissingImports]

    cloth, room, index = cache / "cloth.png", cache / "room_0.hdr", cache / "cloth.json"
    if not (cloth.exists() and room.exists() and index.exists()):
        cache.mkdir(parents=True, exist_ok=True)
        rng, size = np.random.default_rng(0), 1024  # a grey cloth that repeats without a seam, a few faint creases
        image, frequency = np.zeros((size, size)), np.fft.fftfreq(size, d=1.0 / size)
        radius = np.hypot(*np.meshgrid(frequency, frequency))
        for cycles, amplitude in ((3.0, 0.010), (10.0, 0.010), (40.0, 0.012), (200.0, 0.014)):
            spectrum = np.fft.fft2(rng.standard_normal((size, size))) * np.exp(-0.5 * (radius / cycles) ** 2)
            noise = np.real(np.fft.ifft2(spectrum))
            image += amplitude * noise / noise.std()
        u, v = np.meshgrid(np.arange(size) / size, np.arange(size) / size)
        directions = ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2))
        for _ in range(int(rng.integers(3, 9))):
            a, b = directions[int(rng.integers(len(directions)))]
            phase = a * u + b * v - rng.random()
            distance = (phase - np.round(phase)) / np.hypot(a, b)
            image += rng.uniform(-0.03, 0.03) * np.exp(-0.5 * (distance / rng.uniform(0.004, 0.02)) ** 2)
        value = np.round(255.0 * np.clip(0.80 * (1.0 + image), 0.0, 1.0)).astype(np.uint8)
        cv2.imwrite(str(cloth), value)
        index.write_text(json.dumps({"cloth.png": float(linear(value.astype(float)).mean())}))
        # a room (lat-long, row 0 straight up): dim ceiling with bright panels, lighter walls, a dim floor
        rng, (width, height) = np.random.default_rng(0), (1024, 512)
        azimuth = (np.arange(width) + 0.5) / width * 2.0 * np.pi
        elevation = 0.5 * np.pi - (np.arange(height) + 0.5) / height * np.pi
        azimuth, elevation = np.meshgrid(azimuth, elevation)
        x, y, z = np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)
        walls, ceiling, floor = np.array((rng.uniform(2.5, 4.0), rng.uniform(2.0, 3.0))), rng.uniform(1.5, 2.0), 0.9
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.minimum(walls[0] / np.abs(x), walls[1] / np.abs(y))
            up, down = np.where(z > 0, ceiling / z, np.inf), np.where(z < 0, floor / -z, np.inf)
        radiance = np.where(up < reach, 0.15, np.where(down < reach, 0.12, 0.0))
        on_wall = np.clip((reach * z + floor) / (ceiling + floor), 0.0, 1.0)
        radiance = np.where((up >= reach) & (down >= reach), 0.55 + 0.20 * on_wall, radiance)
        pitch, panel, offset = np.array((1.8, 1.2)), np.array((0.6, 0.6)), rng.uniform(0.0, 1.8, 2)
        px, py = np.mod(x * up + offset[0], pitch[0]), np.mod(y * up + offset[1], pitch[1])
        radiance = np.where((up < reach) & (px < panel[0]) & (py < panel[1]), rng.uniform(6.0, 10.0), radiance)
        weight = np.clip(z, 0.0, None) * np.cos(elevation)  # lights a level surface as a uniform dome of 1
        radiance = radiance / ((radiance * weight).sum() / weight.sum())
        cv2.imwrite(str(room), np.repeat(radiance[..., None], 3, axis=2).astype(np.float32))
    return {"cloth": cloth, "mean": json.loads(index.read_text())["cloth.png"], "room": room}


def _material(stage: Any, path: str, rgb: Sequence[float], roughness: float, metallic: float) -> Any:
    from pxr import Gf, Sdf, UsdShade  # pyright: ignore[reportMissingImports]

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear(np.clip(rgb, 0, 255)).tolist()))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _frame(stage: Any, path: str, rows: np.ndarray, origin: Any):
    """A transform op on `path`: local axes `rows` (scale included) at `origin`."""
    from pxr import Gf, UsdGeom  # pyright: ignore[reportMissingImports]

    matrix = np.eye(4)
    matrix[:3, :3], matrix[3, :3] = rows, origin
    UsdGeom.Xformable(stage.GetPrimAtPath(path)).AddTransformOp().Set(Gf.Matrix4d(*matrix.flatten().tolist()))


def _hifi(stage: Any, root: str, hifi: str, links: Sequence[str]) -> List[str]:
    """Every link's visuals from Sharpa's high-fidelity model, its materials on the hand with the real hand's finish."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt  # pyright: ignore[reportMissingImports]

    official = Usd.Stage.Open(hifi)
    source, looks, local = official.GetDefaultPrim(), f"{root}/Looks", {}
    gain, rough, metal = dict(LOOK.hifi_gain), dict(LOOK.hifi_roughness), dict(LOOK.hifi_metallic)

    def material(path: Any, finish: Optional[str] = None) -> Any:
        if (path, finish) not in local:
            name = finish or (path.name if path.name.isascii() else f"m{len(local)}")
            prim = stage.DefinePrim(f"{looks}/hifi_{name}", "Material")
            prim.GetReferences().AddReference(Sdf.Reference(hifi, path))
            local[path, finish] = prim
        return UsdShade.Material(local[path, finish])

    for name in links:
        theirs = source.GetChild(name).GetChild("visuals") if source.GetChild(name) else None
        if not theirs or not any(True for _ in Usd.PrimRange(theirs)):
            continue
        mine = stage.DefinePrim(f"{root}/{name}/hifi_visuals", "Xform")
        mine.GetReferences().AddReference(Sdf.Reference(hifi, theirs.GetPath()))
        mine.SetInstanceable(False)
        for prim in Usd.PrimRange(theirs, Usd.TraverseInstanceProxies()):  # bind copies of outside materials here
            relationship = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel()
            targets = relationship.GetTargets() if relationship else []
            if not targets:
                continue
            path, finish = targets[0], None
            if path.HasPrefix(theirs.GetPath()):  # the thumb pad's textured material is on its collision copy
                if name != "right_thumb_DP" or official.GetPrimAtPath(path):
                    continue
                path = theirs.GetParent().GetPath().AppendPath("collisions/mesh_right_thumb_DP_visual_new_01/Looks")
                path = path.AppendChild(targets[0].name)
                if not official.GetPrimAtPath(path) or not official.GetPrimAtPath(path).IsA(UsdShade.Material):
                    continue
                finish = "thumb_pad"
            here = stage.GetPrimAtPath(f"{mine.GetPath()}{str(prim.GetPath())[len(str(theirs.GetPath())) :]}")
            strength = UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relationship)
            if path.name == "Metal_hand" and name.endswith("_DP"):
                finish = "distal_shell"
            elif path.name == "Metal_001" and "thumb" in name:
                finish = "thumb_hinge"
            UsdShade.MaterialBindingAPI.Apply(here).Bind(material(path, finish), bindingStrength=strength)
            fingers = name.endswith(("_MP", "_PP")) and "thumb" not in name
            if fingers and path.name in ("Metal_hand", "Gray002") and prim.IsA(UsdGeom.Subset):
                # the inlay and the pads: the outer 3.5 mm of the back (link -y for MP, -z for PP)
                mesh, axis = UsdGeom.Mesh(prim.GetParent()), 1 if name.endswith("_MP") else 2
                transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(mesh.GetPrim(), theirs.GetParent())
                depths = np.asarray(mesh.GetPointsAttr().Get()) @ np.asarray(transform)[:3, axis]
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                corners = depths[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())]
                centres = np.add.reduceat(corners, np.cumsum(counts) - counts) / counts
                faces = np.asarray(UsdGeom.Subset(prim).GetIndicesAttr().Get(), dtype=int)
                back = centres[faces] < depths.min() + 0.0035
                if back.any():
                    UsdGeom.Subset(here).GetIndicesAttr().Set(Vt.IntArray(faces[~back].tolist()))
                    subset = UsdShade.MaterialBindingAPI(here.GetParent()).CreateMaterialBindSubset(
                        "back_" + prim.GetName(), Vt.IntArray(faces[back].tolist())
                    )
                    finish = (
                        ("middle_pad" if name.endswith("_MP") else "proximal_pad")
                        if path.name == "Gray002"
                        else "finger_inlay"
                    )
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material(path, finish), bindingStrength=strength)  # fmt: skip
    names = {str(prim.GetPath()): prim.GetName().removeprefix("hifi_") for prim in local.values()}
    shaders = [p for prim in local.values() for p in Usd.PrimRange(prim) if p.IsA(UsdShade.Shader)]
    shaders += [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdShade.Shader) and "/hifi_visuals/" in str(p.GetPath())]  # fmt: skip
    for prim in shaders:  # the base colours scaled to the real frames; the textured fingertips tinted
        shader = UsdShade.Shader(prim)
        texture = shader.GetInput("diffuse_texture")
        if texture and texture.Get() and "Screw" not in str(prim.GetPath()):
            tint = LOOK.thumb_tint if "Default_Base_color" in str(texture.Get()) else LOOK.tip_tint
            shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
            continue
        name = names.get(str(prim.GetParent().GetPath()))
        if name == "distal_shell":
            shader.GetInput("bump_factor").Set(0.22)
        if name in metal:
            shader.GetInput("metallic_constant").Set(metal[name])
        if name in rough:
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(rough[name])
        colour = shader.GetInput("diffuse_color_constant")
        if name in gain and colour and colour.Get() is not None:
            colour.Set(Gf.Vec3f(*np.clip(np.array(colour.Get()) * gain[name], 0.0, 1.0).tolist()))
    return sorted(prim.GetName() for prim in local.values())


def look_usd(
    pen: str, mount: str, hifi: str, cache: Path, links: Sequence[str]
) -> Tuple[Path, List[Tuple[str, str, Tuple]]]:
    """One world of the real scene as a USD in `cache` (hand `links` and pen as bodies, the table, its lights, camera).

    Returns:
        The USD and the looks `randomize` redraws: shader path in the world, colour input, its colour.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # pyright: ignore[reportMissingImports]

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    env, assets = "/Look", textures(cache)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, env).GetPrim())
    hand = f"{env}/hand"
    UsdGeom.Xform.Define(stage, hand)
    for name in links:  # each link a body, which the renderer poses per picture
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"{hand}/{name}").GetPrim())
    looks = [f"hand/Looks/{name}" for name in _hifi(stage, hand, hifi, links)]
    fixture = {name: _material(stage, f"{hand}/Looks/real_{name}", rgb, r, m) for name, rgb, r, m in LOOK.fixture}
    looks += [f"hand/Looks/real_{name}" for name in fixture]
    # behind the wrist, on the palm link: the arm's last link, the printed ring, the hand's base and the marker paddle
    flange = np.asarray(LOOK.t_flange_palm)
    to_palm = np.linalg.inv(flange)
    palm = lambda p: np.asarray(p, dtype=float) @ to_palm[:3, :3].T + to_palm[:3, 3]
    out, side, axis = np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))
    axes = np.stack((out, side, axis)) @ to_palm[:3, :3].T
    scope = f"{hand}/right_hand_C_MC/real_fixtures"
    UsdGeom.Xform.Define(stage, scope)
    for name, look, start, end, radius in (("arm", "steel", -0.110, 0.0, 0.0375), ("ring", "print", -0.002, 0.008, 0.0315),
                                           ("base", "steel", 0.008, 0.026, 0.029)):  # fmt: skip
        a, b = palm((0, 0, start)), palm((0, 0, end))
        z = (b - a) / np.linalg.norm(b - a)
        u = np.cross(z, (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        UsdGeom.Cylinder.Define(stage, f"{scope}/{name}")  # radius 1, height 2 along z
        _frame(stage, f"{scope}/{name}", np.stack((u * radius, np.cross(z, u) * radius, 0.5 * (b - a))), 0.5 * (a + b))
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{scope}/{name}")).Bind(fixture[look])
    for name, radial, half_width, height in (("neck", (0.030, 0.0640), 0.0150, (0.0, 0.004)),
                                             ("head", (0.0632, 0.1376), 0.0372, (-0.002, 0.004))):  # fmt: skip
        centre = out * 0.5 * (radial[0] + radial[1]) + axis * 0.5 * (height[0] + height[1])
        half = np.array((0.5 * (radial[1] - radial[0]), half_width, 0.5 * (height[1] - height[0])))
        UsdGeom.Cube.Define(stage, f"{scope}/{name}")  # edge 2
        _frame(stage, f"{scope}/{name}", axes * half[:, None], palm(centre))
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{scope}/{name}")).Bind(fixture["print"])
    cell, centre = 0.070 / 6.0, out * 0.1004 + axis * 0.0042
    corners = ((-1, 1), (-1, -1), (1, -1), (1, 1))
    white = [[centre + out * (1.5 - r) * cell - side * (c - 1.5) * cell + a * out * cell / 2 + b * side * cell / 2
              for a, b in corners] for r, bits in enumerate(LOOK.aruco) for c, bit in enumerate(bits) if bit]  # fmt: skip
    black = [[centre + a * out * 0.035 + b * side * 0.035 - axis * 0.0001 for a, b in corners]]
    for name, look, quads in (("marker", "black", black), ("marker_cells", "white", white)):
        mesh = UsdGeom.Mesh.Define(stage, f"{scope}/{name}")
        mesh.CreatePointsAttr([tuple(float(v) for v in p) for p in palm(np.array(quads)).reshape(-1, 3)])
        mesh.CreateFaceVertexCountsAttr([4] * len(quads))
        mesh.CreateFaceVertexIndicesAttr(list(range(4 * len(quads))))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(fixture[look])
    # the pen (its pose written per picture): the printed shaft and turns of tape, placed on the shaft's straight part
    spec, r = PENS[pen], PENS[pen]["radius"]
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"{env}/pen").GetPrim())
    shaft = UsdGeom.Capsule.Define(stage, f"{env}/pen/geometry")
    shaft.CreateRadiusAttr(r)
    shaft.CreateHeightAttr(spec["length"] - 2 * r)
    shaft.CreateAxisAttr("Z")
    looks.append("pen/geometry/material")
    UsdShade.MaterialBindingAPI.Apply(shaft.GetPrim()).Bind(_material(stage, f"{env}/pen/geometry/material", LOOK.pen_rgb, 0.84, 0.0))  # fmt: skip
    tape = _material(stage, f"{env}/pen/tape_material", (34.0, 34.0, 36.0), 0.35, 0.0)
    for end, sign, count in (("a", 1.0, LOOK.tape[0]), ("b", -1.0, LOOK.tape[1])):
        for k in range(count):
            band = UsdGeom.Capsule.Define(stage, f"{env}/pen/tape_{end}{k}")
            band.CreateRadiusAttr(r + 0.0002)
            band.CreateHeightAttr(0.018)
            band.CreateAxisAttr("Z")
            band.AddTranslateOp().Set(
                Gf.Vec3d(0.0, 0.0, sign * (0.5 * (spec["length"] - 2 * r) - 0.0005 - k * 0.026 - 0.009))
            )
            UsdShade.MaterialBindingAPI.Apply(band.GetPrim()).Bind(tape)
    # the table at the nominal mount: the textured cloth, the black table beyond it, the arm's base on its plate
    table, layout = f"{env}/table", ground(mount)
    xform = UsdGeom.Xform.Define(stage, table)
    xform.AddTranslateOp().Set(Gf.Vec3d(*layout["pos"].tolist()))
    x, y, z, w = layout["xyzw"]
    xform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    base, forward = layout["base"], layout["forward"]
    left = np.array((-forward[1], forward[0]))
    cloth = [base + forward * a + left * b for a, b in ((-0.06, -1.5), (2.94, -1.5), (2.94, 1.5), (-0.06, 1.5))]
    top = UsdGeom.Mesh.Define(stage, f"{table}/top")
    top.CreatePointsAttr([(float(px), float(py), 0.0) for px, py in cloth])
    top.CreateFaceVertexCountsAttr([4])
    top.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    top.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    top.CreateDoubleSidedAttr(True)
    top.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(top).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([tuple(float(v) for v in p / 3.0) for p in cloth])
    material = UsdShade.Material.Define(stage, f"{table}/Looks/cloth")
    shader = UsdShade.Shader.Define(stage, f"{table}/Looks/cloth/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    output.SetRenderType("material")
    for kind in ("Surface", "Displacement", "Volume"):
        getattr(material, f"Create{kind}Output")("mdl").ConnectToSource(output)
    tint = linear(LOOK.cloth_rgb) / assets["mean"]
    for key, kind, value in (("diffuse_texture", "Asset", Sdf.AssetPath(str(assets["cloth"]))),
                             ("diffuse_tint", "Color3f", Gf.Vec3f(*tint.tolist())),
                             ("reflection_roughness_constant", "Float", 0.9), ("metallic_constant", "Float", 0.0),
                             ("specular_level", "Float", 0.0), ("texture_translate", "Float2", Gf.Vec2f(0.0, 0.0)),
                             ("texture_rotate", "Float", 0.0), ("texture_scale", "Float2", Gf.Vec2f(1.0, 1.0))):  # fmt: skip
        shader.CreateInput(key, getattr(Sdf.ValueTypeNames, kind)).Set(value)
    UsdShade.MaterialBindingAPI.Apply(top.GetPrim()).Bind(material)
    mats = {name: _material(stage, f"{table}/Looks/{name}", rgb, rough, 0.0) for name, rgb, rough in LOOK.ground}
    board = UsdGeom.Mesh.Define(stage, f"{table}/board")
    board.CreatePointsAttr([(float(base[0] + a), float(base[1] + b), -0.003) for a, b in ((-4, -4), (4, -4), (4, 4), (-4, 4))])  # fmt: skip
    board.CreateFaceVertexCountsAttr([4])
    board.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    board.CreateDoubleSidedAttr(True)
    board.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(board.GetPrim()).Bind(mats["bare"])
    frame = np.array(((forward[0], forward[1], 0.0), (-forward[1], forward[0], 0.0), (0.0, 0.0, 1.0)))
    for name, kind, near, far, width, low, high, look in (("arm_rim", "Cube", 0.090, 0.035, 0.105, -0.002, 0.002, "rim"),
                                                          ("arm_plate", "Cube", 0.082, 0.035, 0.097, 0.0, 0.012, "plate"),
                                                          ("arm_base", "Cylinder", 0.0, 0.0, 0.063, 0.012, 0.312, "arm")):  # fmt: skip
        getattr(UsdGeom, kind).Define(stage, f"{table}/{name}")
        centre = base + forward * 0.5 * (near - far)
        half = (
            np.array((0.5 * (near + far), width, 0.5 * (high - low)))
            if kind == "Cube"
            else np.array((width, width, 0.15))
        )
        _frame(stage, f"{table}/{name}", frame * half[:, None], (centre[0], centre[1], 0.5 * (high + low)))
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{table}/{name}")).Bind(mats[look])
    # per world a ceiling panel and two luminaires the metal reflects (the room's dome: `room_usda`)
    disk = UsdLux.DiskLight.Define(stage, f"{env}/ceiling_light")
    disk.CreateIntensityAttr(450.0)
    disk.CreateRadiusAttr(1.2)
    disk.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    disk.AddTranslateOp().Set(Gf.Vec3d(0.60, 0.90, 1.90))
    for name, py, height in (("left", -0.61, 0.44), ("right", 0.73, 0.49)):
        panel = UsdLux.RectLight.Define(stage, f"{env}/reflected_panels/{name}")
        panel.CreateWidthAttr(0.66)
        panel.CreateHeightAttr(height)
        panel.CreateIntensityAttr(2520.0)
        panel.CreateDiffuseAttr(0.0)
        panel.AddTranslateOp().Set(Gf.Vec3d(-0.44, py, 1.13))
    camera = UsdGeom.Camera.Define(stage, f"{env}/camera")
    (width, height), (offset_x, offset_y) = view()["tile"], view()["offset"]
    focal = np.asarray(view()["K"])[[0, 1], [0, 1]].mean() / width
    for key, value in (("focalLength", focal), ("horizontalAperture", 1.0), ("verticalAperture", height / width),
                       ("horizontalApertureOffset", offset_x), ("verticalApertureOffset", offset_y), ("focusDistance", 400.0),
                       ("fStop", 0.0)):  # fmt: skip
        camera.GetPrim().GetAttribute(key).Set(float(value))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 2.0))
    camera.CreateProjectionAttr("perspective")
    entries = []  # each look's shader, its colour input and that colour, which `randomize` scales
    for material in looks:
        prim = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(f"{env}/{material}")) if p.IsA(UsdShade.Shader))
        shader = UsdShade.Shader(prim)
        texture = shader.GetInput("diffuse_texture")
        textured = bool(texture and texture.Get())
        name = (
            "diffuseColor"
            if shader.GetShaderId() == "UsdPreviewSurface"
            else "diffuse_tint"
            if textured
            else "diffuse_color_constant"
        )
        value = shader.GetInput(name).Get() if shader.GetInput(name) else None
        nominal = tuple(value) if value is not None else (1.0, 1.0, 1.0) if textured else (0.18, 0.18, 0.18)
        entries.append((str(prim.GetPath())[len(env) + 1 :], f"inputs:{name}", nominal))
    path = cache / f"look_{pen}_{mount}.usda"
    stage.GetRootLayer().Export(str(path))
    return path, entries


def room_usda(cache: Path, num_envs: int) -> str:
    """The lights every world shares, as USDA prims under `/World`: the room's dome and the fills on the pens."""
    lines = [
        f"""
    def DomeLight "light" {{
        color3f inputs:color = (1, 1, 1)
        float inputs:intensity = 500
        asset inputs:texture:file = @{textures(cache)["room"]}@
        token inputs:texture:format = "latlong"
        bool visibleInPrimaryRay = 1
    }}"""
    ]
    pens = ", ".join(f"</World/envs/env_{i}/pen/geometry>" for i in range(num_envs))
    for name, direction, intensity in LOOK.pen_fill:  # fill on the matte shafts of every world's pen, no shadows
        x, y, z, w = _xyzw_to(direction)
        lines.append(f"""
    def DistantLight "{name}" (prepend apiSchemas = ["CollectionAPI:lightLink", "CollectionAPI:shadowLink"]) {{
        float inputs:angle = 30
        color3f inputs:color = (1, 1, 1)
        float inputs:intensity = {intensity}
        bool inputs:normalize = 1
        float inputs:specular = 0
        bool collection:lightLink:includeRoot = 0
        rel collection:lightLink:includes = [{pens}]
        rel collection:shadowLink:excludes = </World>
        quatf xformOp:orient = ({w}, {x}, {y}, {z})
        uniform token[] xformOpOrder = ["xformOp:orient"]
    }}""")
    return "".join(lines)


class PenCamera:
    """The GWGQ camera in every world of a sim: a `RenderConfig`'s ovrtx tiled render of the real scene (`look_usd`).

    Args:
        sim: The worlds (`robokit.sim.Sim`).
        pen: The pen of `PENS`.
        mount: The hand's mount (`palm_flat` for the GWGQ camera's pose).
        hifi: Sharpa's high-fidelity `right_sharpa_wave.usda` (`sharpa-urdf-usd-xml`, `wave_01/...`).
        cache: Where the look USD, the cloth's texture and the dome's room are written.
        pictured: The first worlds, which get pictures; None: every world.
    """

    def __init__(
        self, sim: Any, pen: str, mount: str, hifi: str, cache: str = str(RUNS_DIR / "pen_spin_rgb"),
        pictured: Optional[int] = None,
    ):  # fmt: skip
        import ovrtx  # pyright: ignore[reportMissingImports]
        from ovrtx import PrimMode  # pyright: ignore[reportMissingImports]

        from robokit.sim import RenderConfig

        self.device, n = sim.data.torch.xpos.device, sim.nworld
        self.n, self.view = n, view()
        folder, m = Path(cache).resolve(), sim.mjm
        bodies = [m.body("right_hand_C_MC").id]  # the hand's links from its palm, breadth first, as added
        for b in bodies:
            bodies += [c for c in range(m.nbody) if m.body_parentid[c] == b]
        usd, self.looks = look_usd(pen, mount, hifi, folder, [m.body(b).name for b in bodies])
        width, height = self.view["tile"]
        self.focal0 = float(np.asarray(self.view["K"])[[0, 1], [0, 1]].mean() / width)  # of a horizontal aperture 1
        fovy = math.degrees(2.0 * math.atan(0.5 * height / width / self.focal0))
        product = (
            '        token omni:rtx:background:source:type = "domeLight"\n'
            "        float omni:rtx:rt:ambientLight:intensity = 1.0"
        )
        options = {"usd": str(usd), "pictured": pictured, "world": room_usda(folder, n), "product": product,
                   "spacing": LOOK.spacing}  # fmt: skip
        poses = np.tile((0, 0, 0, 1.0, 0, 0, 0), (n, 1))
        self.camera = RenderConfig(poses, (width, height), fovy, options={"ovrtx": options}).build(sim, "ovrtx")
        self.renderer = self.camera.renderer
        cameras = [f"/World/envs/env_{i}/camera" for i in range(n)]
        self.renderer.write_attribute(cameras, "clippingRange", np.tile((0.02, 2.0), (n, 1)).astype(np.float32))
        # every tile takes the first camera's projection: its focal length is the one a reset can jitter
        self.focal = torch.full((1,), self.focal0, device=self.device)
        self.focal_binding = self.renderer.bind_attribute(prim_paths=cameras[:1], attribute_name="focalLength",
                                                          dtype="float32", prim_mode=PrimMode.EXISTING_ONLY,
                                                          flags=ovrtx.BindingFlag.OPTIMIZE)  # fmt: skip
        data = camera_data()
        mount_rot = torch.as_tensor(_rotation(HAND.mount_wxyz(mount)), device=self.device)
        self.mount = (mount_rot, torch.tensor((0.0, 0.0, HAND.mount_height), dtype=torch.float64, device=self.device))
        self.nominal = torch.as_tensor(np.asarray(data["T_palm_cam"]), device=self.device).expand(n, 4, 4).clone()
        self.set_cameras(torch.ones(n, dtype=torch.bool, device=self.device), self.nominal)
        field = np.asarray(data["response_field"], dtype=np.float32)
        self.field = torch.as_tensor(crop_field(field, data["response_size"]), device=self.device)
        self.offset = float(data["response_offset"])
        self.gain, self.strength = torch.ones(n, device=self.device), torch.ones(n, device=self.device)
        self.cloth_mean = textures(folder)["mean"]

    def set_cameras(self, mask: torch.Tensor, T_palm_cam: torch.Tensor):
        """The masked worlds' cameras at `T_palm_cam` `(num_envs, 4, 4)` (OpenCV axes) against the nominal mount."""
        rot, pos = self.mount
        R = rot @ T_palm_cam[:, :3, :3].double() @ torch.diag(torch.tensor((1.0, -1.0, -1.0), dtype=torch.float64, device=self.device))  # fmt: skip
        t = pos + (rot @ T_palm_cam[:, :3, 3:].double())[..., 0]
        T = self.camera.T_world_cam  # row vectors, which the renderer writes per picture
        T[:, :3, :3] = torch.where(mask[:, None, None], R.transpose(-1, -2), T[:, :3, :3])
        T[:, 3, :3] = torch.where(mask[:, None], t, T[:, 3, :3])

    def jitter(self, mask: torch.Tensor, generator: torch.Generator, position_m: float, angle_deg: float, focal: float):
        """Move the masked worlds' cameras, turn them, scale world 0's focal length (all tiles take its projection)."""
        n, device = self.n, self.device
        u = lambda *shape: 2.0 * torch.rand(n, *shape, device=device, generator=generator, dtype=torch.float64) - 1.0
        T_palm_cam = self.nominal.clone()
        T_palm_cam[:, :3, 3] += position_m * u(3)
        vector = math.radians(angle_deg) * u(3)
        angle = vector.norm(dim=-1, keepdim=True)
        x, y, z = (vector / angle.clamp(min=1e-12)).unbind(-1)
        zero = torch.zeros_like(x)
        cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).view(n, 3, 3)
        eye = torch.eye(3, dtype=torch.float64, device=device)
        turn = eye + angle.sin()[..., None] * cross + (1.0 - angle.cos())[..., None] * (cross @ cross)
        T_palm_cam[:, :3, :3] = self.nominal[:, :3, :3] @ turn
        self.set_cameras(mask, T_palm_cam)
        factor = 1.0 + focal * (2.0 * torch.rand(n, device=device, generator=generator) - 1.0)
        self.focal.copy_(torch.where(mask[:1], self.focal0 * factor[:1], self.focal))  # ovrtx reads it later

    def render(self) -> torch.Tensor:
        """Every world's picture, uint8 sRGB `(num_envs, 144, 192, 3)`, before the camera's response."""
        return self.finish(self.start())

    def start(self) -> Any:
        """Queue the render of every world as it is now; `finish` waits for it, other GPU work can run meanwhile."""
        import ovrtx  # pyright: ignore[reportMissingImports]

        stream = torch.cuda.current_stream().cuda_stream
        self.focal_binding.write(self.focal, data_access=ovrtx.DataAccess.ASYNC, cuda_stream=stream)
        return self.camera.start()

    def finish(self, pending: Any) -> torch.Tensor:
        """The pictures of a `start`."""
        x0, y0 = self.view["cut"]
        return self.camera.finish(pending)[:, y0 : y0 + 144, x0 : x0 + 192].contiguous()

    def respond(self, picture: torch.Tensor) -> torch.Tensor:
        """The real camera's response: on linear values, times `gain`, times the field drawn toward 1 by `strength`."""
        value = picture.float() / 255.0
        value = torch.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
        value = (
            value
            * self.gain[:, None, None, None]
            * (1.0 + self.strength[:, None, None, None] * (self.field[None, ..., None] - 1.0))
        )
        value = (value + self.offset).clamp(0.0, 1.0)
        value = torch.where(value <= 0.0031308, 12.92 * value, 1.055 * value.clamp(min=1e-8) ** (1.0 / 2.4) - 0.055)
        return (255.0 * value + 0.5).to(torch.uint8)

    def randomize(self, rng: np.random.Generator):
        """Every world's new look: the cloth's colour and texture placement, the hand's and the fixtures' colours."""
        n, worlds = self.n, [f"/World/envs/env_{i}" for i in range(self.n)]
        gain = 1.0 + 0.08 * (2.0 * rng.random((n, 1)) - 1.0)
        rgb = np.asarray(LOOK.cloth_rgb) * gain + 3.0 * rng.standard_normal((n, 3))
        cloth = [f"{w}/table/Looks/cloth/Shader" for w in worlds]
        for name, value in (("diffuse_tint", linear(np.clip(rgb, 0.0, 255.0)) / self.cloth_mean),
                            ("texture_translate", rng.random((n, 2))),
                            ("texture_rotate", np.degrees(rng.uniform(-np.pi, np.pi, n)))):  # fmt: skip
            self.renderer.write_attribute(cloth, f"inputs:{name}", value.astype(np.float32))
        common = 1.0 + 0.7 * 0.12 * (2.0 * rng.random((n, 1)) - 1.0)
        factor = common * (1.0 + 0.3 * 0.12 * (2.0 * rng.random((n, len(self.looks))) - 1.0))
        for k, (path, name, nominal) in enumerate(self.looks):
            colour = np.clip(np.asarray(nominal)[None] * factor[:, k : k + 1], 0.0, 1.0)
            self.renderer.write_attribute([f"{w}/{path}" for w in worlds], name, colour.astype(np.float32))

    def close(self):
        self.camera.close()


def crop_field(field: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """The response field (per 40 px cell of the frame) over the student's 192 x 144 crop."""
    import cv2  # pyright: ignore[reportMissingImports]

    full = cv2.resize(field, tuple(size), interpolation=cv2.INTER_LINEAR)
    x, y, w, h = LOOK.box
    return cv2.resize(full[y : y + h, x : x + w], (192, 144), interpolation=cv2.INTER_AREA)


class Student(torch.nn.Module):
    """The RGB student: a conv encoder of the last `frames` pictures and an MLP of the joints' history."""

    def __init__(self, frames: int = 2, proprio: int = 3 * 88, channels: tuple = (32, 64, 128, 128)):
        super().__init__()
        nn, layers, last = torch.nn, [], 3 * frames
        for k, width in enumerate(channels):
            layers += [nn.Conv2d(last, width, 5 if k == 0 else 3, stride=2, padding=2 if k == 0 else 1), nn.ELU()]
            last = width
        self.pad = (
            -3 * frames % 8
        )  # zero channels: the first conv's input then fits the tensor cores without cuDNN's copy
        if self.pad:  # their weights are zero and get zero gradients, so they stay zero: the same network
            conv = layers[0]
            layers[0] = torch.nn.utils.skip_init(
                nn.Conv2d, 3 * frames + self.pad, conv.out_channels, 5, stride=2, padding=2
            )
            with torch.no_grad():
                layers[0].weight.zero_()[:, : 3 * frames] = conv.weight
                layers[0].bias.copy_(conv.bias)
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.image = nn.Sequential(nn.Linear(last * (144 // 16) * (192 // 16), 512), nn.ELU())
        self.proprio = nn.Sequential(nn.Linear(proprio, 256), nn.ELU())
        self.trunk = nn.Sequential(nn.Linear(768, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU())
        self.action, self.aux = nn.Linear(256, 22), nn.Linear(256, 7)
        self.register_buffer("mean", torch.zeros(proprio))
        self.register_buffer("var", torch.ones(proprio))
        self.register_buffer("count", torch.tensor(1e-4))

    def update_normalizer(self, proprio: torch.Tensor):
        """Running mean and variance of the proprioception."""
        mean, var, n = proprio.mean(0), proprio.var(0), proprio.shape[0]
        delta, total = mean - self.mean, self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + var * n + delta.square() * self.count * n / total) / total
        self.count = total

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> tuple:
        x = torch.nn.functional.pad(images.float().div(255.0) - 0.5, (0, 0, 0, 0, 0, self.pad))
        proprio = ((proprio - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-10.0, 10.0)
        h = self.trunk(torch.cat((self.image(self.encoder(x)), self.proprio(proprio.to(x.dtype))), -1))
        return self.action(h), self.aux(h)


@dataclass
class DistillConfig:
    teacher: str
    """A `train` checkpoint (`<run>/model_N.pt`); its run's `config.json` holds the task."""
    out: str
    hifi: str
    """Sharpa's `right_sharpa_wave.usda` (sharpa-urdf-usd-xml's `wave_01/sharpa_wave_high_fidelity`)."""
    num_envs: int = 1024
    strength: float = 1.0
    """The task's domain randomization."""
    iterations: int = 3000
    log_every: int = 10
    save_every: int = 250
    seed: int = 0


def distill(cfg: DistillConfig):
    """DAgger: the teacher labels every state, the RGB student acts after a ramp."""
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    run = json.loads((Path(cfg.teacher).parent / "config.json").read_text())
    if run.get("hand", "sharpa") != "sharpa":
        raise SystemExit(f"distill: the RGB student pictures Sharpa's high-fidelity hand, not {run['hand']}'s")
    known = {f.name for f in fields(PenSpinConfig)}
    saved = {k: v for k, v in run["task"].items() if k in known}  # older runs kept the backend and constants in it
    task = PenSpinConfig(**{**saved, "num_envs": cfg.num_envs, "start_mode": "uniform", "chain_probability": 1.0,
                            "randomization_strength": cfg.strength, "seed": cfg.seed})  # fmt: skip
    torch.manual_seed(cfg.seed)
    env = Env(replace(PEN_SPIN, num_envs=task.num_envs, scene=Build(build_scene, task=task)))
    n, device = cfg.num_envs, torch.device(task.device)
    spin = env.component(Spin)
    # the teacher's networks (older runs had more PPO fields)
    teacher = ppo.PPO(env, presets.pen_spin.restored(run["learner"])).actor
    teacher.load_state_dict(torch.load(cfg.teacher, map_location=device)["actor"])
    teacher.eval()
    camera = PenCamera(env.sim, task.pen, task.mount, cfg.hifi, pictured=n - 64)  # the teacher's: none
    rng, generator = np.random.default_rng(cfg.seed), torch.Generator(device=device).manual_seed(cfg.seed)
    shifts = torch.Generator().manual_seed(cfg.seed)  # on the host: the update's picture shifts, no GPU wait
    u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(n, *shape, device=device, generator=generator)
    ids = torch.arange(n, device=device)
    reference = ids >= n - 64  # the last 64 worlds: the teacher always acts
    heldout = (ids >= n - 128) & ~reference  # the 64 before: the student always acts, never learned from
    train_ = ~(reference | heldout)
    groups = {"train": train_, "heldout": heldout, "reference": reference}
    draws = {k: torch.ones(n, *s, device=device) for k, s in (("speed", (1, 1)), ("balance", (1, 1, 3)), ("blur", (1, 1, 1)),
                                                               ("grain", (1, 1, 1)))}  # fmt: skip
    delay = torch.zeros(n, dtype=torch.long, device=device)
    pool = lambda x: torch.nn.functional.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)

    def redraw(mask: torch.Tensor):
        """New camera pose, camera response and picture latency for the worlds just reset."""
        m = mask[:, None, None]
        draws["speed"] = torch.where(m, u(0.6, 1.1, 1, 1), draws["speed"])  # the joint speeds' scale
        camera.jitter(mask, generator, 0.005, 0.7, 0.01)  # up to 5 mm a palm axis, 0.7 deg a camera axis, 1% focal
        camera.gain = torch.where(mask, u(0.85, 1.2), camera.gain)
        camera.strength = torch.where(mask, u(0.6, 1.3), camera.strength)
        for key, lo, hi, shape in (
            ("balance", 0.98, 1.02, (1, 1, 3)),
            ("blur", 0.0, 0.5, (1, 1, 1)),
            ("grain", 0.0, 2.0, (1, 1, 1)),
        ):
            draws[key] = torch.where(mask[:, None, None, None], u(lo, hi, *shape), draws[key])
        nonlocal delay
        delay = torch.where(mask, torch.randint(0, 3, (n,), device=device, generator=generator), delay)  # 0-2 steps

    def render(pending: Any = None) -> torch.Tensor:
        """Every world's picture as the student sees it (uint8, n x 3 x 144 x 192), of a `camera.start` if given."""
        picture = camera.respond(camera.finish(camera.start() if pending is None else pending))
        value = (picture.float() * draws["balance"]).permute(0, 3, 1, 2)
        value = torch.lerp(value, pool(value), draws["blur"])
        value = value + draws["grain"] * torch.randn(value.shape, device=device, generator=generator)
        return value.clamp(0.0, 255.0).round().to(torch.uint8).contiguous()

    net = Student().to(device).to(memory_format=torch.channels_last)  # of the last 2 pictures
    optimizer = Adam(net.parameters(), lr=3e-4)
    # fused elementwise work and tuned convolutions for full minibatches (a shorter last one runs as is) and for acting
    compiled, acting = torch.compile(net, mode="max-autotune-no-cudagraphs"), torch.compile(net)
    period, slots = 2, 3  # a picture every 2 steps; kept: the student's 2 and 1 for a delay of up to 2 steps
    horizon, minibatch = 16, 4096  # the steps an iteration collects, the samples a minibatch learns from
    learners = torch.nonzero(train_)[:, 0]
    capacity = 4 * len(learners) * horizon  # 4 iterations' kept samples, a ring; row `capacity`: discarded
    buffer = {"images": torch.zeros(capacity + 1, 3 * 2, 144, 192, dtype=torch.uint8, device=device),
              "proprio": torch.zeros(capacity + 1, 3 * 88, device=device), "action": torch.zeros(capacity + 1, 22, device=device),
              "aux": torch.zeros(capacity + 1, 7, device=device)}  # fmt: skip
    head, size = torch.zeros((), dtype=torch.long, device=device), torch.zeros((), dtype=torch.long, device=device)
    obs = env.get_observation()
    redraw(torch.ones(n, dtype=torch.bool, device=device))
    recent = render()[:, None].repeat(1, slots, 1, 1, 1)
    warm = torch.full((n,), 2 * period, dtype=torch.long, device=device)  # steps the teacher acts after a reset
    goals, age, step = spin.goal_count.clone(), 0, 0
    totals = {k: torch.zeros(3, device=device) for k in groups}  # goals, losses, steps
    losses, batches, log, start = torch.zeros(2, device=device), 0, (out / "log.jsonl").open("a"), time.time()
    clock, pending = {"collect": 0.0, "update": 0.0}, None
    looks = lambda it: it % 16 == 0  # new materials every 16 iterations
    for it in range(cfg.iterations):
        beta = max(0.0, 1.0 - it / 100)  # the teacher's share of the learners' steps: 1 to 0 in 100 iterations
        tick = time.time()
        if pending is None and looks(it):  # material writes for every world at once: they slow the next picture
            camera.randomize(rng)
        net.eval()
        with torch.no_grad():
            for _ in range(horizon):
                fresh = warm > 0
                if step % period == 0:
                    picture, pending = render(pending), None
                    recent = torch.where(
                        fresh[:, None, None, None, None],
                        picture[:, None],
                        torch.cat((picture[:, None], recent[:, :-1]), 1),
                    )
                    age = 0
                skip = torch.div((delay - age).clamp_min(0) + period - 1, period, rounding_mode="floor")
                images = torch.cat([recent[ids, skip + k] for k in (1, 0)], 1)  # the last 2, oldest first
                frames = obs["policy"].view(n, 3, -1)[..., :88].clone()
                frames[..., 22:44] *= draws["speed"]
                proprio = frames.flatten(1)
                label = teacher(obs["policy"]).clamp(-1.0, 1.0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    guess, _ = acting(images.contiguous(memory_format=torch.channels_last), proprio)
                guess = guess.float().clamp(-1.0, 1.0)
                use_teacher = (train_ & (torch.rand(n, device=device, generator=generator) < beta)) | reference | fresh
                action = torch.where(use_teacher[:, None], label, guess)
                keep = ~fresh[learners]  # the kept samples' places in the ring, counted on the GPU
                rows = torch.where(keep, (head + keep.long().cumsum(0) - 1) % capacity, capacity)
                truth = spin.truth[learners, 0]
                x, y, z = truth[:, 3:6].unbind(-1)
                aux = torch.cat(
                    (truth[:, :3] / 0.03, torch.stack((y * y - z * z, 2 * y * z, 2 * x * y, 2 * x * z), -1)), -1
                )
                for key, value in (("images", images), ("proprio", proprio), ("action", label)):
                    buffer[key].index_copy_(0, rows, value[learners])
                buffer["aux"].index_copy_(0, rows, aux)
                head, size = (head + keep.sum()) % capacity, (size + keep.sum()).clamp(max=capacity)
                _, _, terminated, truncated, _ = env.step(action)
                lost, done = spin.failure.clone(), terminated | truncated  # the step's losses, which the reset clears
                obs, _ = env.reset(options={"reset_mask": done})
                age, step = age + 1, step + 1
                warm = torch.where(done, 2 * period, (warm - 1).clamp_min(0))
                gained = (spin.goal_count - goals).clamp_min(0).float()
                goals = spin.goal_count.clone()
                for name, mask in groups.items():  # products, not mask indexing, which waits on the GPU
                    totals[name] += torch.stack(((gained * mask).sum(), (lost & mask).sum(), mask.sum()))
                redraw(done)
        if it + 1 < cfg.iterations and step % period == 0:  # the next picture renders while the student learns
            if looks(it + 1):
                camera.randomize(rng)
            pending = camera.start()
        torch.cuda.synchronize()
        clock["collect"] += time.time() - tick
        tick = time.time()
        net.train()
        count = int(size)  # one wait per iteration
        batches += 2 * -(-count // minibatch)
        newest = (head - 1 - torch.arange(min(count, len(learners) * horizon), device=device)) % capacity
        net.update_normalizer(buffer["proprio"][newest])
        for _ in range(2):  # epochs
            for index in torch.randperm(count, device=device, generator=generator).split(minibatch):
                pictures = buffer["images"][index]
                moves = torch.randint(-4, 5, (32, 2), generator=shifts).tolist()  # one shift per 32nd of the batch
                edges = torch.linspace(0, len(index), 33).round().long().tolist()
                shifted = torch.empty_like(pictures)
                rows_, cols_ = torch.arange(144, device=device), torch.arange(192, device=device)
                for (dy, dx), a, b in zip(moves, edges[:-1], edges[1:]):
                    shifted[a:b] = (
                        pictures[a:b]
                        .index_select(2, (rows_ + dy).clamp(0, 143))
                        .index_select(3, (cols_ + dx).clamp(0, 191))
                    )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted, estimate = (compiled if len(index) == minibatch else net)(
                        shifted.contiguous(memory_format=torch.channels_last), buffer["proprio"][index]
                    )
                action_loss = (predicted.float() - buffer["action"][index]).square().mean()
                aux_loss = (estimate.float() - buffer["aux"][index]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                (action_loss + aux_loss).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                losses += torch.stack((action_loss.detach(), aux_loss.detach()))  # summed on the GPU: no wait
        torch.cuda.synchronize()
        clock["update"] += time.time() - tick
        if it % cfg.log_every == 0 or it == cfg.iterations - 1:
            row = {"iteration": it, "beta": round(beta, 3), "time": round(time.time() - start, 1)}
            row.update(
                action_loss=float(losses[0]) / max(batches, 1),
                aux_loss=float(losses[1]) / max(batches, 1),
                **{k: round(v, 2) for k, v in clock.items()},
            )
            for name, (g, lost, steps) in totals.items():
                minutes = float(steps) * env.dt / 60.0
                row[f"{name}_turns_per_min"], row[f"{name}_losses_per_min"] = (
                    round(float(g) / 4.0 / minutes, 2),
                    round(float(lost) / minutes, 3),
                )
            log.write(json.dumps(row) + "\n")
            log.flush()
            print("DISTILL " + json.dumps(row), flush=True)
            totals = {k: torch.zeros(3, device=device) for k in groups}
            losses.zero_()
            batches = 0
            clock = {"collect": 0.0, "update": 0.0}
        if (it + 1) % cfg.save_every == 0 or it == cfg.iterations - 1:
            torch.save(
                {"student": net.state_dict(), "iteration": it + 1, "config": asdict(cfg)}, out / f"student_{it + 1}.pt"
            )
    camera.close()


if __name__ == "__main__":
    cfg = tyro.cli(
        Union[
            Annotated[Config, tyro.conf.subcommand("train")],
            Annotated[LibraryConfig, tyro.conf.subcommand("library")],
            Annotated[DistillConfig, tyro.conf.subcommand("distill")],
        ]
    )
    {Config: train, LibraryConfig: library, DistillConfig: distill}[type(cfg)](cfg)
