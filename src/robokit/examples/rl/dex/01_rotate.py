# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "robokit[mjwarp,pt-cu126]",
#     "dexcontrol==0.4.4", "dexcomm==0.4.19", "dexbot-utils==0.4.5",  # deploy: the Vega-1's SDK
# ]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportOptionalCall=false
# pyright: reportPrivateImportUsage=false
"""Train a hand to spin a cylinder with PPO, sensing only what the real hand senses, then deploy Sharpa's.

Usage:
    uv run src/robokit/examples/rl/dex/01_rotate.py train --out runs/s0 --seed 0
    uv run src/robokit/examples/rl/dex/01_rotate.py train --out runs/leap --hand leap  # any of `end_effectors.NAMES`
    uv run src/robokit/examples/rl/dex/01_rotate.py eval --policy runs/s0/policy.pt
    # palm up on the Dexmate Vega-1's right arm: first in sim, then for real
    uv run src/robokit/examples/rl/dex/01_rotate.py deploy --policy runs/s0/policy.pt --sim
    uv run src/robokit/examples/rl/dex/01_rotate.py deploy --policy runs/s0/policy.pt
    # the sim in the browser (viser), the cylinder's size, mass, friction and grasp set on the page
    uv run src/robokit/examples/rl/dex/01_rotate.py deploy --policy runs/s0/policy.pt --sim --view
    # from row 440 of the size's grasp cache (`--sim --view` shows them); `--hand-serial` picks one of several hands
    uv run src/robokit/examples/rl/dex/01_rotate.py deploy --policy runs/s0/policy.pt --grasp 440
"""

import itertools
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
import tyro
import warp as wp
from torch import nn

from robokit.assets import RUNS_DIR
from robokit.env import Build, Env, EnvConfig, Observation, Reward, Scene, Use, joint_indices
from robokit.helpers.ik import IKSolver
from robokit.helpers.ik import presets as ik_presets
from robokit.helpers.rl import ppo, presets
from robokit.real import DexmateDriver, DexmateDriverConfig, SharpaDriver, SharpaDriverConfig
from robokit.tasks.dex.rotate import (
    ROTATE,
    SCALES,
    SPEC,
    Grasps,
    History,
    Randomize,
    Rotation,
    Target,
    build_scene,
)
from robokit.xform.numpy import matrix_to_quaternion


SDK_DEB = (  # the Sharpa hand's SDK, which `SharpaDriver` installs on its first connect
    "https://github.com/sharpa-robotics/sharpa-wave-sdk/releases/download/v5.0.2/sharpa-wave-sdk_5.0.2_amd64.deb"
)


class Actor(nn.Module):
    """The deployable student policy, `ppo.PPO`'s actor: 30 frames (Sharpa's: 1470 values) to actions in [-1, 1].

    Args:
        frame: A frame's size, the joints, their targets and the fingertip forces (Sharpa's: 49).
        joints: The actions.
        extra: Values after the frames.
        std: The actions' initial noise.
    """

    squash = True  # PPO sends its samples through tanh

    def __init__(self, frame: int, joints: int, extra: int, std: float):
        super().__init__()
        f, self.f, self.k = frame, frame, 3 * frame + extra  # the MLP's direct input: the last 3 frames, then `extra`
        self.obs_normalizer = ppo.Normalizer(SPEC.hist * f + extra)
        # sharpa-rl-lab's ProprioAdaptTConv: 30 frames -> per-frame MLP -> 3 temporal convolutions -> a 32-D latent
        self.frame = nn.Sequential(nn.Linear(f, f), nn.ReLU(), nn.Linear(f, f), nn.ReLU())
        self.time = nn.Sequential(nn.Conv1d(f, f, 9, stride=2), nn.ReLU(), nn.Conv1d(f, f, 5), nn.ReLU(),
                                  nn.Conv1d(f, f, 5), nn.ReLU())  # fmt: skip
        self.proj = nn.Linear(3 * f, 32)
        dims = (self.k + 32, 512, 256, 128)
        layers = [layer for a, b in zip(dims, dims[1:]) for layer in (nn.Linear(a, b), nn.ELU())]
        self.net = nn.Sequential(*layers, nn.Linear(dims[-1], joints))
        self.log_std = nn.Parameter(torch.full((joints,), math.log(std)))

    def dist(self, obs: torch.Tensor, std_range: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.obs_normalizer(obs)
        h = self.frame(x[:, : SPEC.hist * self.f].view(-1, SPEC.hist, self.f))
        z = torch.tanh(self.proj(self.time(h.transpose(1, 2)).flatten(1)))
        return self.net(torch.cat([x[:, -self.k :], z], -1)), self.log_std.exp().clamp(*std_range)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.dist(obs, (0.0, math.inf))[0])


def build_train_scene(hand: str = "sharpa") -> Scene:
    """The 5 smallest sizes as 32-gons, the fingertips sensing every contact as the real ones do."""
    return build_scene(hand, scales=SCALES[:5], sides=32, touch_all=True)


TRAIN = replace(  # wider than the eval's: the policy then holds in Isaac Sim too
    ROTATE,
    num_envs=4000,
    scene=build_train_scene,
    observations={"policy": [Observation(History.observation)], "critic": [Observation(History.clean)]},
    components={
        **ROTATE.components,
        "policy/0": Use(History, gain=0.4),
        # fewer drops at the start; friction 0.15-1.25 (the eval's: 0.75-1.25); no dry joint friction
        "randomize": Use(Randomize, qnoise=0.1, friction=(0.15, 1.25), spin=0.0, joint=0.0),
    },
)


@dataclass
class TrainConfig:
    out: str
    hand: str = "sharpa"
    """The hand, one of `robokit.assets.robots.end_effectors.NAMES`."""
    num_envs: int = TRAIN.num_envs
    """Sim worlds, split evenly over the sizes."""
    physics: str = "mjwarp"
    """The physics backend (`robokit.sim.BACKENDS`)."""
    direct: float = 0.0
    """Direct control, target = the default grasp + direct * action (0.25); 0: incremental."""
    privileged: bool = False
    """`"policy"` also gets the privileged state, as a PPO teacher's (not deployable)."""
    fpen: float = 0.0
    """The penalty per N of each fingertip's true contact force above `fpen_n`."""
    fpen_n: float = 0.0
    learner: ppo.PPOConfig = presets.rotate
    """PPO's settings (`--learner.lr`, ...); `init_std` is the actor's."""
    seed: int = 0
    launched: float = 0.0
    """Launch time (time.time()); the budget counts from it (0: from now)."""
    budget: float = 595.0
    """Seconds from launch to the saved policy."""
    max_steps: int = 0
    """Also stop after this many env steps (0: the budget only), to match a faster GPU's budget on a slower one."""
    fpen_ramp: bool = False
    """The task's `fpen` ramps from 0 at 30% of the training (the budget, or `max_steps` if set) to full at 70%."""


def task(base: EnvConfig, direct: float, privileged: bool, gain: float = 1.0, fpen: float = 0.0, fpen_n: float = 0.0):
    """`base` with its control, its policy's privileged state and its force penalty."""
    return replace(
        base,
        components={
            **base.components,
            "action": Use(Target, direct=direct),
            "policy/0": Use(History, gain=gain, privileged=privileged),
            "rotation": Use(Rotation, threshold=fpen_n),
        },
        rewards={**base.rewards, "force": Reward(Rotation.reward, weight=-fpen, name="force")},
    )


def train(cfg: TrainConfig):
    t_start = cfg.launched or time.time()
    torch.manual_seed(cfg.seed * 1000)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.txt"
    log.write_text("")
    (out / "config.json").write_text(json.dumps(asdict(cfg)))

    def say(msg: str):
        line = f"[{time.time() - t_start:7.0f}s] {msg}"
        print(line, flush=True)
        with log.open("a") as f:
            f.write(line + "\n")

    def ramp(step: int):  # `step`: env steps per world so far
        frac = step * env.num_envs / cfg.max_steps if cfg.max_steps else (time.time() - t_start) / cfg.budget
        env.weights["force"] = -cfg.fpen * min(1.0, max(0.0, (frac - 0.3) / 0.4))

    env, scales = (
        Env(
            task(
                replace(
                    TRAIN, num_envs=cfg.num_envs, physics=cfg.physics, scene=Build(build_train_scene, hand=cfg.hand)
                ),
                cfg.direct,
                cfg.privileged,
                0.4,
                cfg.fpen,
                cfg.fpen_n,
            )
        ),
        SCALES[:5],
    )
    env.curriculum = ramp if cfg.fpen_ramp else None
    joints = len(env.action_names)
    frame = env.component(History).hist.shape[-1]  # the joints, their targets and the fingertip forces
    actor = Actor(frame, joints, SPEC.priv * cfg.privileged, cfg.learner.init_std)
    learner = ppo.PPO(env, cfg.learner, actor=actor)
    say("setup done")
    deadline, steps_done = t_start + cfg.budget, 0
    while time.time() < deadline and not 0 < cfg.max_steps <= steps_done:
        learner.update(env)
        steps_done += env.num_envs * cfg.learner.horizon
        if learner.it % 50 == 0:
            say(f"it {learner.it} steps {steps_done / 1e6:.1f}M reward/step {float(learner.reward):.4f} "
                f"std {float(actor.log_std.exp().mean()):.3f} lr {float(learner.opt.param_groups[0]['lr']):.1e}")  # fmt: skip
    deploy = {"grasp_scale": 1.0 if 1.0 in scales else scales[0], "direct": cfg.direct,
                  "privileged": cfg.privileged, "hand": cfg.hand}  # fmt: skip
    traced = torch.jit.trace(actor.eval(), learner.obs["policy"][:1])  # (1, 1470) -> actions; any batch size runs
    torch.jit.save(traced, str(out / "policy.pt"), _extra_files={"deploy.json": json.dumps(deploy)})
    train_s, it = time.time() - t_start, learner.it
    say(f"trained {it} iterations ({steps_done / 1e6:.1f}M steps), saved at {train_s:.0f} s")
    del env, learner
    result = evaluate(lambda obs: actor(obs["policy"]), direct=cfg.direct, privileged=cfg.privileged, hand=cfg.hand)
    say(
        "[eval] "
        + " ".join(f"{k} {v:.3f}" for k, v in result.items())
        + f" (trained {steps_done / train_s:.0f} steps/s)"
    )
    (out / "result.json").write_text(json.dumps(dict(train_s=train_s, iterations=it, steps=steps_done, **result)))


@torch.no_grad()
def evaluate(
    act: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    per_size: int = 30,
    seed: int = 0,
    direct: float = 0.0,
    privileged: bool = False,
    hand: str = "sharpa",
) -> Dict[str, float]:
    """The protocol: one 20 s episode per scene, `per_size` scenes per size; per-size means, averaged."""
    torch.manual_seed(seed)
    scene = Build(build_scene, hand=hand)
    env = Env(task(replace(ROTATE, num_envs=per_size * len(SCALES), scene=scene), direct, privileged))
    obs = env.get_observation()
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    ret, angle, alive, drop = (torch.zeros(env.num_envs, device=env.device) for _ in range(4))
    for _ in range(SPEC.episode):
        _, r, dropped, timeout, _ = env.step(act(obs))
        w = env.component(Rotation).angvel[:, 2]  # rad/s about z, before the resets clear it
        obs = env.reset(options={"reset_mask": dropped | timeout})[0]
        ret += r * active
        angle += w * SPEC.dt * active
        alive += SPEC.dt * active
        drop += (dropped & active).float()
        active &= ~(dropped | timeout)
    by_size = lambda x: float(x.view(len(SCALES), -1).mean(1).mean())
    return {"ret": by_size(ret), "speed": by_size(angle) / 20.0, "angle": by_size(angle), "survival": by_size(alive),
                "drop_rate": by_size(drop)}  # fmt: skip


@dataclass
class EvalConfig:
    policy: str
    """`policy.pt` from `train`: the TorchScript actor."""
    per_size: int = 30
    seed: int = 0


@dataclass
class DeployConfig:
    policy: str
    """`policy.pt` from `train`: the TorchScript actor, with the grasp's size inside."""
    hand_position: Tuple[float, float, float] = (0.45, -0.25, 1.0)
    """Where the right hand's base goes, palm up and fingers forward (m, in the Vega-1's base frame)."""
    arm_velocity: float = 0.2
    """Each arm joint's speed cap (rad/s)."""
    hand_velocity: float = 0.5
    """Each hand joint's speed cap (rad/s) on its way to the grasp and to rest."""
    episodes: int = 1
    seconds: float = 20.0
    """Each episode's length (s)."""
    grasp: int = 0
    """The row of the size's grasp cache each episode starts from: the hand's pose and, in sim, the cylinder's."""
    hand_serial: Optional[str] = None
    """The Sharpa hand's serial number, on a rig with several; unset: the first one found."""
    out: str = str(RUNS_DIR / "rotate.npz")
    """An `.npz` of each step's `q`, `force`, `target`, `late` and `episode`."""
    sim: bool = False
    """The hand and cylinder in MuJoCo Warp, the arm only solved for; nothing real connects."""
    view: bool = False
    """With `--sim`: watch it in the browser (viser), episodes until Ctrl+C, each as the page's controls set it."""


def deploy(cfg: DeployConfig):
    """Raise the Vega-1's right hand palm up, then run the policy episode by episode, each from the grasp."""
    from robokit.assets.robots.assembly import vega_sharpa  # fetch the robots' assets
    from robokit.assets.robots.end_effectors import sharpa_hand

    if cfg.view and not cfg.sim:
        raise SystemExit("deploy: --view shows the sim; add --sim")
    files = {"deploy.json": ""}
    actor = torch.jit.load(cfg.policy, map_location="cpu", _extra_files=files).eval()
    d = json.loads(files["deploy.json"] or "{}")
    scale, direct = float(d.get("grasp_scale", 1.0)), float(d.get("direct", 0.0))  # as it trained
    if d.get("hand", "sharpa") != "sharpa":
        raise SystemExit(f"deploy: the real hand is Sharpa's, not {d['hand']}'s")
    wp.init()
    arm_robot = vega_sharpa.load_upper_body()
    arm_names = arm_robot.spec.actuated_joint_names
    config = replace(  # one world, its policy's frames without the sim's noise, no pushes
        ROTATE,
        num_envs=1,
        observations={"policy": [Observation(History.observation)]},
        components={
            **ROTATE.components,
            "action": Use(Target, direct=direct),
            "policy/0": Use(History, qnoise=0.0, delay=0.0),
            "randomize": Use(Randomize, pushes=False),
        },
    )
    sim_hand = lambda size: Env(replace(config, scene=Build(build_scene, scales=(size,))))
    if cfg.sim:  # the task's hand and cylinder at the grasp's size; the arm starts at rest
        arm, hand_driver = None, None
        hand = sim_hand(scale)
        cache = hand.component(Grasps).cache  # (1, rows, 22 joints + the cylinder's pose)
        q_arm = np.array([vega_sharpa.REST_Q.get(name, 0.0) for name in arm_names])
    else:
        serial = cfg.hand_serial
        arm = DexmateDriver(DexmateDriverConfig(max_velocity=cfg.arm_velocity))
        hand_driver = SharpaDriver(SharpaDriverConfig(serial=serial, sdk_deb=SDK_DEB))  # the policy's own pace
        hand = Env(replace(config, scene=None, devices={"hand": hand_driver}))
    names = hand.action_names
    grasp = np.array(SPEC.q_default) if direct else SPEC.grasps("sharpa", scale)[cfg.grasp, :22]
    log = {k: [] for k in ("q", "force", "target", "late", "episode")}
    if cfg.view:  # the page: the sim's hand and cylinder, and what the next episode's reset sets
        import mujoco
        import viser

        from robokit.utils.visualize_utils import ViserMjcf

        server, shown, again = viser.ViserServer(), None, threading.Event()
        status = server.gui.add_markdown("")
        pause = server.gui.add_checkbox("pause", False)
        server.gui.add_button("reset", hint="a new episode now").on_click(lambda _: again.set())
        speed = server.gui.add_slider("speed", 0.1, 1.0, 0.1, 1.0, hint="1: real time")
        with server.gui.add_folder("next episode"):
            size = server.gui.add_slider(
                "scale", SCALES[0], SCALES[-1], 0.1, scale, hint="1.0: 40 mm across, 32 mm tall"
            )
            mass = server.gui.add_slider("mass (g)", 5, 300, 1, 50, hint="the training's: 10 to 250")
            friction = server.gui.add_slider("friction", 0.15, 1.25, 0.05, 1.0, hint="x the nominal coefficient, 2.0")
            gain = server.gui.add_slider(
                "force gain", 0.4, 2.5, 0.1, 1.0, hint="x the fingertip forces the policy reads"
            )
            any_gravity = server.gui.add_checkbox(
                "any gravity", False, hint="from any direction, as in training; else down, as on the robot"
            )
            random_grasp = server.gui.add_checkbox("random grasp", False, hint="a random row of the size's grasp cache")
            pick = server.gui.add_number("grasp", cfg.grasp, min=0, max=cache.shape[1] - 1, step=1, hint="as `--grasp`")

        @server.on_client_connect
        def center_camera(client: viser.ClientHandle):
            anchor = hand.component(Grasps).anchor.cpu().numpy()
            client.camera.position = anchor + np.array([-0.15, -0.12, 0.12])
            client.camera.look_at = anchor  # set last: moving the camera also moves it

    try:
        # --- the arm: IK for the palm-up hand, then move there after Enter ---
        if arm is not None:
            arm.connect()
            q_arm = np.asarray(arm.get_measurement()["q"][0])[joint_indices(arm.joint_names, arm_names)]
        device = str(wp.get_device())
        state = arm_robot.state(q=wp.from_numpy(q_arm[None].astype(np.float32), dtype=wp.float32, device=device))
        ik = IKSolver(ik_presets.smooth, robot=arm_robot, target_links="right_hand_C_MC", device=device)
        right = [name.startswith("R_arm") for name in arm_names]
        ik.set_active_joint_mask([float(r) for r in right])
        # palm x axis up and tilted 20 deg toward the wrist, finger z axis forward and 20 deg up
        c, s = np.cos(np.radians(70)), np.sin(np.radians(70))
        q_wxyz_base_palm = matrix_to_quaternion(np.array([[-c, 0, s], [0, -1, 0], [s, 0, c]], np.float32))
        target = np.concatenate([cfg.hand_position, q_wxyz_base_palm]).astype(np.float32)
        goal = ik.solve_numpy(target[None], prev_state=state, init_state=state).q.numpy()[0]
        reached = arm_robot.forward_kinematics_numpy(goal[None], device=device)[0]
        reached = reached[arm_robot.link_names.index("right_hand_C_MC")]
        error = np.linalg.norm(reached[:3] - target[:3])
        if error > 0.005 or abs(float(np.dot(reached[3:], q_wxyz_base_palm))) < 0.999:
            raise SystemExit(f"deploy: no palm-up arm pose at {cfg.hand_position} ({error * 1000:.0f} mm off)")
        print(f"arm: largest joint move {np.abs(goal - q_arm)[right].max():.3f} rad to palm up")
        if arm is not None:
            input("keep the space clear and the e-stop at hand; Enter to move, Ctrl+C to abort ")
            palm_up = {name: float(q) for name, q, r in zip(arm_names, goal, right) if r}
            print(f"arm palm up, off by {arm.move_to(palm_up, cfg.arm_velocity):.4f} rad")

        # --- the hand: to the grasp, then the policy, episode by episode ---
        hand.connect()
        g, world = cfg.grasp, ""
        for episode in itertools.count() if cfg.view else range(cfg.episodes):
            if cfg.view:  # the page's values, read once: the size (another one: its own sim), grasp and physics
                kg, fric, fgain, down = mass.value / 1000, friction.value, gain.value, not any_gravity.value
                picked = SCALES[round((size.value - SCALES[0]) / 0.1)]
                if picked != scale:
                    scale, hand = picked, sim_hand(picked)
                    cache = hand.component(Grasps).cache
                if shown != scale:  # the cylinder orange, with a dark stripe up its side and across its top
                    spec = SPEC.scenes(scales=(scale,))[0]
                    radius, half = 0.02 * scale, 0.016 * scale
                    spec.geom("object").material, spec.geom("object").rgba = "", (1.0, 0.6, 0.1, 1.0)
                    stripes = (
                        ((0.001, 0.003, half), (radius, 0, 0)),
                        ((radius / 2, 0.003, 0.001), (radius / 2, 0, half)),
                    )
                    for box, pos in stripes:
                        spec.body("object").add_geom(
                            type=mujoco.mjtGeom.mjGEOM_BOX, size=box, pos=pos, rgba=(0.1, 0.1, 0.1, 1)
                        )
                    if shown is not None:
                        viewer.remove()
                    viewer, shown = ViserMjcf(server, spec.to_xml()), scale
                if random_grasp.value:
                    pick.value = int(torch.randint(cache.shape[1], ()))
                g = int(pick.value)
                physics = hand.component(Randomize)
                physics.mass_range, physics.friction = (kg, kg), (fric, fric)
                world = (
                    f" (scale {scale}, grasp {g}, mass {kg * 1000:.0f} g, friction x{fric:.2f}, force gain {fgain:.1f})"
                )
            if cfg.sim:
                hand.component(Grasps).cache = cache[:, g : g + 1]  # the reset draws a row of it
            if hand_driver is not None:
                hand_driver.move_to(dict(zip(names, grasp.tolist())), cfg.hand_velocity)
                input(f"episode {episode}: place the cylinder in the grasp, then press Enter (Ctrl+C to stop) ")
            # in sim a cached grasp of the cylinder; the target starts at the joints, as at the training's resets
            (obs, _), angle, dropped = hand.reset(), 0.0, False
            if cfg.view:
                hand.component(History).tgain[:] = fgain
                if down:
                    physics.gravity[:] = torch.tensor([0.0, 0.0, -9.81], device=hand.device)
                viewer.update_qpos(hand.sim.data.torch.qpos[0].cpu().numpy())
                again.clear()
            for step in range(int(cfg.seconds / SPEC.dt)):
                tick = time.monotonic()
                with torch.no_grad():
                    action = actor(obs["policy"].cpu())
                obs, _, terminated, _, info = hand.step(action)
                if cfg.sim:  # what only a sim knows: the cylinder's spin and whether it fell
                    angle += float(hand.component(Rotation).angvel[0, 2]) * SPEC.dt
                    dropped = dropped or bool(terminated[0])
                measured = hand.measurements["hand"]
                row = (
                    measured["q"],
                    measured["force"],
                    hand.component(Target).target,
                    info.get("late", False),
                    episode,
                )
                for k, v in zip(log, row):
                    log[k].append(v[0].cpu().numpy() if isinstance(v, torch.Tensor) else v)
                if cfg.view:  # the page at the sim's pace (or slower), until the cylinder falls or a reset
                    t, force = (step + 1) * SPEC.dt, measured["force"][0].norm(dim=-1).tolist()  # thumb first (N)
                    viewer.update_qpos(hand.sim.data.torch.qpos[0].cpu().numpy())
                    status.content = (
                        f"**episode {episode}**{world}\n\n"
                        f"t {t:.1f} s, {angle / 6.2832:.2f} turns, {angle / t:.2f} rad/s"
                        f"{', **dropped**' if dropped else ''}\n\n"
                        f"fingertip forces (N): {' '.join(f'{x:.1f}' for x in force)}"
                    )
                    while pause.value and not again.is_set():
                        time.sleep(0.05)
                    time.sleep(max(0.0, SPEC.dt / speed.value - (time.monotonic() - tick)))
                    if dropped or again.is_set():
                        break
            late = np.array(log["late"])[np.array(log["episode"]) == episode]
            spun = f"; the cylinder turned {angle:.1f} rad{', then fell' if dropped else ''}" if cfg.sim else ""
            print(f"episode {episode}{world}: {int(late.sum())} late ticks of {len(late)}{spun}")
    except KeyboardInterrupt:
        print()
    finally:
        if log["q"]:
            Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cfg.out, **{k: np.array(v) for k, v in log.items()}, joint_names=np.array(names))
            print(f"saved {cfg.out}")
        if hand_driver is not None:
            try:
                hand_driver.move_to(sharpa_hand.REST_Q_RIGHT, cfg.hand_velocity)  # a second Ctrl+C skips it
            except KeyboardInterrupt:
                print()
            except (RuntimeError, ValueError) as error:  # the hand never connected or its loop stopped
                print(f"hand not at rest: {error}")
        hand.disconnect()
        if arm is not None:
            arm.disconnect()


def main(cfg: Union[TrainConfig, EvalConfig, DeployConfig]):
    if isinstance(cfg, TrainConfig):
        return train(cfg)
    if isinstance(cfg, DeployConfig):
        return deploy(cfg)
    files = {"deploy.json": ""}
    actor = torch.jit.load(cfg.policy, map_location="cuda", _extra_files=files)
    d = json.loads(files["deploy.json"] or "{}")
    t = time.time()
    result = evaluate(lambda obs: actor(obs["policy"]), cfg.per_size, cfg.seed, d.get("direct", 0.0),
                      d.get("privileged", False), d.get("hand", "sharpa"))  # fmt: skip
    print(" ".join(f"{k} {v:.3f}" for k, v in result.items()) + f" ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main(tyro.cli(Union[Annotated[TrainConfig, tyro.conf.subcommand("train")],
                        Annotated[EvalConfig, tyro.conf.subcommand("eval")],
                        Annotated[DeployConfig, tyro.conf.subcommand("deploy")]]))  # fmt: skip
