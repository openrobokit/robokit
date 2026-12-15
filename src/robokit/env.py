"""`Env` runs any task from its `EnvConfig`, a gymnasium `VectorEnv` whose devices are a simulation's or a robot's.

Example:
    obs, info = env.reset()
    while True:
        for action in policy.get_action(obs):  # a chunk: one row per `env.dt`
            obs, reward, terminated, truncated, info = env.step(action)
"""

import abc
import contextlib
import gc
import inspect
import logging
import sys
import time
import types
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    overload,
)

import gymnasium as gym
import numpy as np
import warp as wp
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from typing_extensions import Concatenate, ParamSpec

from robokit.types import ArrayLike


if TYPE_CHECKING:
    import torch

logger = logging.getLogger("robokit")
P = ParamSpec("P")
C = TypeVar("C", bound="Component")


class Policy(abc.ABC):
    """Observation to actions: RL actors, MPC, replanning motion planners and retargeters alike, each a subclass."""

    @abc.abstractmethod
    def get_action(self, obs: Dict[str, Any]) -> ArrayLike:
        """Actions `(horizon, worlds, len(env.action_names))`, one row per `env.dt`; one-step policies: horizon 1."""
        ...


class Device(Protocol):
    """A simulated or real device that measures; a driver also has `joint_names` and `send_command(q)`."""

    device: Any
    """Where its measurements live, e.g. `"cpu"`."""

    def connect(self):
        """Open the device; vendor SDKs are imported here, never at module import."""

    def disconnect(self):
        """Release the device."""

    def get_measurement(self) -> Dict[str, "torch.Tensor"]:
        """The latest measurements `(worlds, ...)` by name, e.g. a driver's `"q"` and a camera's `"rgb"`."""
        ...


class _Fn:
    """`fn`, a function or a component's method (`Motion.body_pos`), and its keyword `params`."""

    def __init__(self, fn: Callable, *args: Any, **params: Any):
        if args:
            raise TypeError(f"{getattr(fn, '__qualname__', fn)}: pass parameters by keyword")
        self.fn, self.params = fn, params


class Observation(_Fn):
    """`fn(env, **params)` `(num_envs, ...)` plus U(-`noise`, `noise`); a group's functions are flattened and joined.

    Args:
        pure: The read has stable shape, dtype and device, uses no RNG, and has no side effects or pre-reset readers.
    """

    @overload
    def __init__(
        self,
        fn: Callable[Concatenate["Env", P], Any],
        noise: float = 0.0,
        pure: bool = False,
        *a: P.args,
        **k: P.kwargs,
    ): ...
    @overload
    def __init__(
        self,
        fn: Callable[Concatenate[Any, "Env", P], Any],
        noise: float = 0.0,
        pure: bool = False,
        *a: P.args,
        **k: P.kwargs,
    ): ...
    def __init__(self, fn: Callable, noise: float = 0.0, pure: bool = False, *args: Any, **params: Any):
        super().__init__(fn, *args, **params)
        self.noise = noise
        self.pure = pure  # training may defer this fixed-shape read until reset callbacks have run


class Reward(_Fn):
    """`fn(env, **params)` `(num_envs,)`, times `weight`; the step's reward is the weighted sum times `dt`."""

    @overload
    def __init__(self, fn: Callable[Concatenate["Env", P], Any], weight: float, *a: P.args, **k: P.kwargs): ...
    @overload
    def __init__(self, fn: Callable[Concatenate[Any, "Env", P], Any], weight: float, *a: P.args, **k: P.kwargs): ...
    def __init__(self, fn: Callable, weight: float, *args: Any, **params: Any):
        super().__init__(fn, *args, **params)
        self.weight = weight


class Termination(_Fn):
    """`fn(env, **params)` `(num_envs,)`, ending episodes where nonzero: `terminated`, or `truncated` if `time_out`."""

    @overload
    def __init__(self, fn: Callable[Concatenate["Env", P], Any], time_out: bool = False, *a: P.args, **k: P.kwargs): ...
    @overload
    def __init__(
        self, fn: Callable[Concatenate[Any, "Env", P], Any], time_out: bool = False, *a: P.args, **k: P.kwargs
    ): ...
    def __init__(self, fn: Callable, time_out: bool = False, *args: Any, **params: Any):
        super().__init__(fn, *args, **params)
        self.time_out = time_out
        self.step_limit: Optional[int] = None

    @classmethod
    def after_steps(cls, steps: int) -> "Termination":
        """Time out at a fixed episode age, allowing rollouts to schedule the earliest possible reset.

        Example:
            >>> from types import SimpleNamespace
            >>> end = Termination.after_steps(10)
            >>> end.fn(SimpleNamespace(steps=np.array([1, 10, 11])), **end.params).tolist()
            [False, True, True]
        """
        term = cls(lambda env, steps: env.steps >= steps, time_out=True, steps=steps)
        term.step_limit = steps
        return term


class Reset(_Fn):
    """`fn(env, mask, **params)` starts new episodes in the sim worlds `mask` `(num_envs,)` marks."""

    @overload
    def __init__(self, fn: Callable[Concatenate["Env", Any, P], Any], *a: P.args, **k: P.kwargs): ...
    @overload
    def __init__(self, fn: Callable[Concatenate[Any, "Env", Any, P], Any], *a: P.args, **k: P.kwargs): ...
    def __init__(self, fn: Callable, *args: Any, **params: Any):
        super().__init__(fn, *args, **params)


class Event(_Fn):
    """`fn(env, **params)` after each sim step's rewards, such as a push or a new command."""

    @overload
    def __init__(self, fn: Callable[Concatenate["Env", P], Any], *a: P.args, **k: P.kwargs): ...
    @overload
    def __init__(self, fn: Callable[Concatenate[Any, "Env", P], Any], *a: P.args, **k: P.kwargs): ...
    def __init__(self, fn: Callable, *args: Any, **params: Any):
        super().__init__(fn, *args, **params)


class Action(_Fn):
    """`fn(env, action, **params)`: the action `(num_envs, n)`, within +-`clip` if set, to `device`'s targets.

    Args:
        fn: The action's targets for `device`.
        device: The device (`EnvConfig.devices`) that receives them.
        clip: The bound each action entry is clipped to before `fn`; None: unclipped.
        bound: A symmetric bound for the declared Box action space, independent of `clip`; None: unbounded.
        names: The action entries' names if they differ from `device`'s joint names (`env.action_names`).
    """

    @overload
    def __init__(
        self,
        fn: Callable[Concatenate["Env", Any, P], Any],
        device: str,
        clip: Optional[float] = None,
        bound: Optional[float] = None,
        names: Optional[Tuple[str, ...]] = None,
        *a: P.args,
        **k: P.kwargs,
    ): ...
    @overload
    def __init__(
        self,
        fn: Callable[Concatenate[Any, "Env", Any, P], Any],
        device: str,
        clip: Optional[float] = None,
        bound: Optional[float] = None,
        names: Optional[Tuple[str, ...]] = None,
        *a: P.args,
        **k: P.kwargs,
    ): ...
    def __init__(
        self,
        fn: Callable,
        device: str,
        clip: Optional[float] = None,
        bound: Optional[float] = None,
        names: Optional[Tuple[str, ...]] = None,
        *args: Any,
        **params: Any,
    ):
        super().__init__(fn, *args, **params)
        self.device, self.clip, self.bound, self.names = device, clip, bound, names


class Component:
    """State a task keeps, built once per `Env` from `EnvConfig.components`; its methods serve as the functions.

    Example:
        >>> class Clock(Component):
        ...     def __init__(self, env):
        ...         self.t = 0
        ...
        ...     def step(self, env):
        ...         self.t += 1
        >>> class Alarm(Component):
        ...     def __init__(self, env, clock: Clock, at: int):
        ...         self.clock, self.at = clock, at
        ...
        ...     def ringing(self, env):
        ...         return self.clock.t >= self.at
        >>> config = EnvConfig(
        ...     1,
        ...     0.1,
        ...     {},
        ...     Action(lambda env, a: a, device="j"),
        ...     {},
        ...     components={"clock": Clock, "alarm": Use(Alarm, at=2)},
        ...     events={"alarm": Event(Alarm.ringing)},
        ... )
        >>> [name for name, *_ in config.check()]
        ['clock', 'alarm']
    """

    def reset(self, mask: Any):
        """After the reset functions: new episodes in the worlds `mask` `(num_envs,)` marks."""

    def step(self, env: "Env"):
        """Right after each step's device reads, before the terminations, rewards and events."""


class Use:
    """A component class and its keyword `params`, for `EnvConfig.components`: `Use(Motion, clip=MOTION)`."""

    def __init__(self, cls: Type[Component], **params: Any):
        self.cls, self.params = cls, params


class Build:
    """A scene builder and its keyword `params`, for `EnvConfig.scene`: `Build(build_scene, poles=2)`, built once.

    Example:
        >>> def build_scene(poles: int = 1) -> Scene:
        ...     return Scene(poles)
        >>> Build(build_scene, poles=2)().model
        2
    """

    def __init__(self, fn: Callable[P, "Scene"], *args: P.args, **params: P.kwargs):
        if args:
            raise TypeError(f"{fn.__qualname__}: pass parameters by keyword")
        self.fn: Callable[..., Scene] = fn
        self.params: Dict[str, Any] = params
        self.scene: Optional[Scene] = None
        """The scene, once built: every `Env` of this `Build` (`SimMPC`'s rollouts of an env too) simulates it."""

    def __call__(self) -> "Scene":
        if self.scene is None:
            self.scene = self.fn(**self.params)
        return self.scene


class Scene:
    """A task's scene, which `Env` simulates on `EnvConfig.physics` in `num_envs` worlds of `dt / sim_steps` steps.

    Args:
        model: An `MjModel`, an `MjSpec`, several `MjSpec`s, or an MJCF file's path (numerics `njmax`, `nconmax`).
        nworld: Each scene's worlds, `nworld(num_envs)`; None: `num_envs`, in turn among several scenes.
        setup: `setup(sim)` on the built worlds, e.g. to randomize them; None: none.
        torch_stream: Run torch on the simulator's stream (`Sim.set_torch_stream`).
        options: `build_sim`'s other settings, e.g. `cpu_state=True`, `data`, `key`, `njmax`.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import pathlib, tempfile
        >>> path = pathlib.Path(tempfile.mkdtemp()) / "ball.xml"
        >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/>'
        >>> xml += '<geom size=".1"/></body></worldbody>'
        >>> xml += '<custom><numeric name="nconmax" data="4"/></custom></mujoco>'
        >>> _ = path.write_text(xml)
        >>> sim = Scene(str(path)).simulate(EnvConfig(2, 0.02, {}, None, {}))
        >>> sim.nworld, sim.text("mjcf") == str(path.resolve())
        (2, True)
    """

    def __init__(
        self,
        model: Any,
        nworld: Optional[Callable[[int], Any]] = None,
        setup: Optional[Callable[[Any], None]] = None,
        torch_stream: bool = False,
        **options: Any,
    ):
        self.model, self.nworld, self.setup, self.torch_stream, self.options = (
            model,
            nworld,
            setup,
            torch_stream,
            options,
        )

    def simulate(self, config: "EnvConfig") -> Any:
        """The scene's `robokit.sim.Sim`: `config.num_envs` worlds on `config.physics`, each step `dt / sim_steps`."""
        import mujoco  # pyright: ignore[reportMissingImports]

        from robokit.sim import build_sim

        model, options = self.model, {"dt": config.dt / config.sim_steps, **self.options}
        if isinstance(model, (str, Path)):
            spec = mujoco.MjSpec.from_file(str(model))
            spec.add_text(name="mjcf", data=str(Path(model).resolve()))  # for the task's components to find files
            model = spec.compile()
            numerics = {model.numeric(i).name: model.numeric(i).data for i in range(model.nnumeric)}
            options = {**{name: int(numerics[name][0]) for name in ("njmax", "nconmax") if name in numerics}, **options}
        nworld = config.num_envs if self.nworld is None else self.nworld(config.num_envs)
        if self.nworld is None and isinstance(model, (list, tuple)):  # several scenes: in turn, the first ones' extra
            nworld = np.bincount(np.arange(config.num_envs) % len(model), minlength=len(model)).tolist()
        sim = build_sim(model, config.physics, nworld, **options)
        if self.torch_stream:
            sim.set_torch_stream()
        if self.setup is not None:
            self.setup(sim)
        return sim


class _Camera:
    """A built camera whose `render()` draws once per state: every reader between two steps shares its picture."""

    def __init__(self, view: Any, frames: Dict[str, Any], name: str):
        self.view, self.frames, self.name = view, frames, name

    def render(self) -> Any:
        if self.name not in self.frames:
            self.frames[self.name] = self.view.render()
        return self.frames[self.name]

    def __getattr__(self, name: str) -> Any:  # the renderer's `depth`, `segmentation`, `size`, `close`
        return getattr(self.view, name)


def _component_of(fn: Any, classes: Mapping[str, type], name: str) -> Optional[str]:
    """The component that method `fn` (`Motion.body_pos`) binds to: its class's one, else the one named `name`."""
    parts = fn.__qualname__.split(".") if inspect.isfunction(fn) else []  # not a class, an object or a bound method
    if len(parts) < 2 or parts[-2] == "<locals>":  # a function
        return None
    static = lambda cls: isinstance(inspect.getattr_static(cls, fn.__name__, None), staticmethod)
    if static(vars(inspect.getmodule(fn) or inspect).get(parts[-2])):  # a static method is a function
        return None
    own = lambda cls: any(vars(c).get(fn.__name__) is fn for c in cls.__mro__)  # its own or inherited method
    names = [key for key, cls in classes.items() if own(cls) and not static(cls)]
    if len(names) != 1 and name not in names:
        raise TypeError(f"{name}: {fn.__qualname__} is a method of components {names}, not one (or {name!r})")
    return names[0] if len(names) == 1 else name


@dataclass(frozen=True)
class EnvConfig:
    """A task: its devices and its MDP's functions, which `Env(config)` runs in sim or, without `scene`, for real."""

    num_envs: int
    """Worlds: the leading axis of every observation, action, reward and mask; one for a real robot."""
    dt: float
    """Seconds per control step, the same in sim and real."""
    devices: Mapping[str, Any]
    """Each device by name: a real one, or a sim one's builder `(sim) -> Device`, such as `SimDriver`."""
    actions: Action
    """The policy's action to the targets of one driver."""
    observations: Mapping[str, Sequence[Observation]]
    """Each group, such as `"policy"` and `"critic"`, by name."""
    rewards: Mapping[str, Reward] = field(default_factory=dict)
    terminations: Mapping[str, Termination] = field(default_factory=dict)
    resets: Mapping[str, Reset] = field(default_factory=dict)
    events: Mapping[str, Event] = field(default_factory=dict)
    components: Mapping[str, Union[Type[Component], Use]] = field(default_factory=dict)
    """The state the functions share, each a `Component` subclass (or `Use`) by name; built in order, needs first."""
    scene: Optional[Union[Scene, Callable[[], Scene]]] = None
    """The task's `Scene`, or what makes it once `Env` needs it (`Build(build_scene, poles=2)`); None: a real robot."""
    physics: Any = "mjwarp"
    """The physics backend `Env` simulates `scene` on (`robokit.sim.build_sim`): its name, or its settings."""
    renderer: str = "mujoco"
    """The renderer of each camera whose `RenderConfig` names none (`robokit.sim.RENDERERS`): mujoco, ovrtx or gl."""
    cameras: Mapping[str, Any] = field(default_factory=dict)
    """Each camera (`robokit.sim.RenderConfig`) by name, which `Env` builds as `env.cameras` for the functions."""
    render: Any = None
    """What `env.render()` draws (`robokit.sim.RenderConfig`); None: an overview of each world, 160 by 120 pixels."""
    curriculum: Optional[Callable[["Env", int], None]] = None
    """`curriculum(env, step)`, which trainers call each update with the env steps so far."""
    reward_clip: Optional[Tuple[Optional[float], Optional[float]]] = None
    """The step reward's low and high bound (None: unbounded on that side)."""
    reset_kinematics: bool = True
    """Refresh the poses after reset terms that write positions without updating derived state."""
    skip_empty_reset: bool = False
    """Training can skip an empty reset if it has no effects and only the environment advances episode ages."""
    sim_steps: int = 1
    """Simulation intervals per control step, each lasting `dt / sim_steps` and recomputing the targets."""
    graph_terms: bool = False
    """A CUDA rollout step that stays eager replays each observation and reward as its own CUDA graph."""

    def functions(self) -> List[_Fn]:
        """The action, then each observation, reward, termination, reset and event, in the order `Env` builds them."""
        groups = (self.rewards, self.terminations, self.resets, self.events)
        return [
            self.actions,
            *(f for fs in self.observations.values() for f in fs),
            *(f for g in groups for f in g.values()),
        ]

    def check(self) -> List[Tuple[str, Type[Component], Dict[str, str], Dict[str, Any]]]:
        """Raise where the config breaks a rule that `Env` relies on, else return the components' build plan.

        Raises:
            TypeError: `scene`, unless a lambda, is not annotated to return a `Scene`.
            TypeError: A function is a class: state lives in `components`, and functions are their methods.
            TypeError: A method's class is no component's, or several's and none has the function's name.
            TypeError: A component's `__init__` does not bind: its needs by annotated class, without cycles, then `Use`.
            ValueError: `sim_steps` is invalid or asks for repeated stepping without a simulation.

        Returns:
            plan: Each component's name, class, needs (each argument's component's name) and params, needs first.
        """
        if not isinstance(self.sim_steps, int) or self.sim_steps < 1:
            raise ValueError("sim_steps must be a positive integer")
        if self.sim_steps > 1 and self.scene is None:
            raise ValueError("sim_steps greater than one requires a simulation")
        classes = {}
        for name, spec in self.components.items():
            cls = spec.cls if isinstance(spec, Use) else spec
            if not (isinstance(cls, type) and issubclass(cls, Component)):
                raise TypeError(f"components[{name!r}]: {cls!r} is not a Component subclass")
            classes[name] = cls

        def find(cls: type, by: str, name: str) -> str:
            names = [key for key, value in classes.items() if issubclass(value, cls)]
            if len(names) != 1 and name not in names:
                raise TypeError(f"{by}: {cls.__name__} matches components {names}, not one (or {name!r})")
            return names[0] if len(names) == 1 else name

        build = self.scene.fn if isinstance(self.scene, Build) else self.scene
        if callable(build) and build.__name__ != "<lambda>":  # (`Env` checks a lambda's)
            ret = inspect.signature(build).return_annotation
            ret = vars(sys.modules[build.__module__]).get(ret) if isinstance(ret, str) else ret
            if ret is not Scene:
                raise TypeError(f"{build.__qualname__}: annotate its return with Scene, not {ret!r}")
        terms = {
            "action": self.actions,
            **{f"{g}/{i}": f for g, fs in self.observations.items() for i, f in enumerate(fs)},
        }
        for group in (self.rewards, self.terminations, self.resets, self.events):
            terms.update(group)
        for name, f in terms.items():
            _component_of(f.fn, classes, name)
            if isinstance(f.fn, type):
                raise TypeError(f"{name}: {f.fn.__name__} is a class; list it in components and use its methods")
        plan: List[Tuple[str, Type[Component], Dict[str, str], Dict[str, Any]]] = []
        building: List[str] = []

        def visit(name: str):
            if name in building:
                raise TypeError(f"components: {' -> '.join([*building, name])} is a cycle")
            if any(name == planned[0] for planned in plan):
                return
            building.append(name)
            cls, spec, needs = classes[name], self.components[name], {}
            module = vars(sys.modules[cls.__module__])
            for arg in list(inspect.signature(cls).parameters.values())[1:]:
                hint = module.get(arg.annotation) if isinstance(arg.annotation, str) else arg.annotation
                if isinstance(hint, type) and issubclass(hint, Component):
                    needs[arg.name] = find(hint, f"components[{name!r}].{arg.name}", arg.name)
                    visit(needs[arg.name])
            params = spec.params if isinstance(spec, Use) else {}
            try:
                inspect.signature(cls).bind(None, **needs, **params)
            except TypeError as e:
                raise TypeError(f"components[{name!r}]: {cls.__name__}{inspect.signature(cls)}: {e}") from None
            building.pop()
            plan.append((name, cls, needs, params))

        for name in classes:
            visit(name)
        return plan


class Env(VectorEnv):
    """A gymnasium `VectorEnv` that runs `config` over its worlds, resetting only those `options["reset_mask"]` marks.

    Example:
        >>> # xdoctest: +REQUIRES(module:torch)
        >>> import torch
        >>> class Joint:  # a stand-in driver that reaches each command at once
        ...     device, joint_names, q = "cpu", ("a",), torch.zeros(1, 1)
        ...
        ...     def get_measurement(self):
        ...         return {"q": self.q}
        ...
        ...     def send_command(self, q):
        ...         self.q = q
        >>> config = EnvConfig(
        ...     num_envs=1,
        ...     dt=0.01,
        ...     devices={"joint": Joint()},
        ...     actions=Action(lambda env, action: 2 * action, device="joint"),
        ...     observations={"policy": [Observation(lambda env: env.measurements["joint"]["q"])]},
        ... )
        >>> env = Env(config)
        >>> obs, info = env.reset()
        >>> obs, reward, terminated, truncated, info = env.step(torch.ones(1, 1))
        >>> obs, env.single_action_space, info["late"]
        ({'policy': tensor([[2.]])}, Box(-inf, inf, (1,), float32), False)
    """

    metadata = {"autoreset_mode": AutoresetMode.DISABLED}  # noqa: RUF012 (gymnasium's own attribute)
    devices: Dict[str, Any] = {}  # noqa: RUF012 (none for a hand-written env; a config's own otherwise)
    num_envs: int
    """Worlds: the leading axis of every observation, action, reward and mask."""
    device: Any
    """Where the env's tensors live; `reset` makes its every-world mask there."""
    dt: float
    """Seconds per control step, the same in sim and real."""
    action_names: Tuple[str, ...]
    """What each entry of an action drives, e.g. joint names."""
    robot_path: Optional[str] = None
    """The robot's URDF or MJCF, its joints named as the `action_names` that drive them, or None."""
    sim_interval: int = 0
    """Zero-based inner simulation interval while computing the current targets."""
    action_bound: Any = None
    """Each action's bound for trainers that squash actions (`single_action_space`'s), or None: unbounded."""
    curriculum: Any = None
    """`curriculum(step)`, which trainers call each update to advance training, or None."""
    cameras: Dict[str, Any] = {}  # noqa: RUF012 (none for a hand-written env; a config's own otherwise)
    _camera: Any = None  # what `render` draws with, built at its first call
    _components: Dict[str, Any] = {}  # noqa: RUF012 (none for a hand-written env)

    def __init__(self, config: Optional[EnvConfig] = None):
        import torch

        if config is None:  # a hand-written env sets its own attributes
            return
        plan = config.check()
        self.config, self.num_envs, self.dt = config, config.num_envs, config.dt
        self.metadata = {**Env.metadata, "render_fps": 1 / config.dt}  # a frame per step, as a video recorder plays it
        scene = config.scene() if callable(config.scene) else config.scene
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError(f"{getattr(config.scene, '__qualname__', config.scene)} made {type(scene)}, not a Scene")
        self.scene: Optional[Scene] = scene
        """The task's scene; None on a robot."""
        self.sim: Any = None if scene is None else scene.simulate(config)
        """The scene's worlds, a `robokit.sim.Sim`: their state, and their parts by name (`entity`, `contact`)."""
        if config.sim_steps > 1 and self.sim is None:
            raise ValueError("sim_steps greater than one requires a simulation")
        if hasattr(self.sim, "set_torch_stream"):  # torch on the sim's stream: their work stays ordered, no syncs
            self.sim.set_torch_stream()
        self._frames: Dict[
            str, Any
        ] = {}  # each camera's picture of the state since the last step, reset or observation
        self.cameras: Dict[str, Any] = {
            name: _Camera(camera.build(self.sim, config.renderer), self._frames, name)
            for name, camera in config.cameras.items()
        }
        """Each of `config.cameras` by name: its renderer, whose `render()` gives every world's picture, once a step."""
        self.devices: Dict[str, Any] = {
            name: device(self.sim) if callable(device) else device for name, device in config.devices.items()
        }
        driver = self.devices[config.actions.device]
        self.action_names = tuple(driver.joint_names) if config.actions.names is None else config.actions.names
        self.device = driver.device
        self.action_bound = config.actions.bound
        n, size = self.num_envs, (self.num_envs, len(self.action_names))
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        """Steps since each world's reset."""
        self.action, self.last_action = torch.zeros(size, device=self.device), torch.zeros(size, device=self.device)
        """The policy's action this step and the step before, zero after a reset."""
        self.weights = {name: reward.weight for name, reward in config.rewards.items()}
        """Each reward's weight, which a curriculum may change."""
        self.terminated = self.truncated = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.measurements: Dict[str, Dict[str, Any]] = {}
        """Each device's latest measurements, read after each step and reset."""
        self.reward = torch.zeros(n, device=self.device)
        """The last step's reward."""
        self.reward_values: Dict[str, Any] = {}
        """Each reward's value `(num_envs,)` at the last step, before its weight."""
        self._weight_list = list(self.weights.values())  # and on the device, in reward order:
        self._weights = torch.tensor(self._weight_list, device=self.device) * self.dt  # the step's reward: x dt
        self._never = torch.zeros(n, dtype=torch.bool, device=self.device)  # kept, as a captured step reads them
        self._zeros = torch.zeros(n, device=self.device)
        self._components: Dict[str, Any] = {}  # each component by name
        self._tick: Optional[float] = None
        self._instance_resets: List[Callable] = []  # each component's `reset(mask)`, if it overrides it
        self._instance_steps: List[Callable] = []  # each component's `step(env)`, if it overrides it
        classes = {name: cls for name, cls, _, _ in plan}
        if config.scene is None:  # a real robot builds only the components its action and observations use
            used = [
                ("action", config.actions),
                *((f"{g}/{i}", f) for g, fs in config.observations.items() for i, f in enumerate(fs)),
            ]
            keep = {_component_of(f.fn, classes, name) for name, f in used} - {None}
            for name, _, needs, _ in reversed(plan):  # users after their needs
                if name in keep:
                    keep.update(needs.values())
            plan = [part for part in plan if part[0] in keep]
        for name, cls, needs, params in plan:
            make: Any = cls  # its own `__init__`, which `check` bound
            component = self._components[name] = make(
                self, **{k: self._components[v] for k, v in needs.items()}, **params
            )
            if cls.reset is not Component.reset:  # the base's hooks do nothing
                self._instance_resets.append(component.reset)
            if cls.step is not Component.step:
                self._instance_steps.append(component.step)

        def build(name: str, f: _Fn) -> Tuple[Callable, Dict[str, Any]]:
            owner = _component_of(f.fn, {key: type(value) for key, value in self._components.items()}, name)
            if owner is not None:  # a component's method, bound to it
                return types.MethodType(f.fn, self._components[owner]), f.params
            return f.fn, f.params

        self._action = build("action", config.actions)
        self._observations = {
            group: [(*build(f"{group}/{i}", obs), obs.noise) for i, obs in enumerate(observations)]
            for group, observations in config.observations.items()
        }
        sim = self.sim is not None  # a real robot runs only the action and the observations
        self._rollout_sim_step = getattr(self.sim, "rollout_step", None)
        observations = [obs for group in config.observations.values() for obs in group]
        self._observe_once = all(obs.pure for obs in observations)
        self._noise_inputs: Optional[List[torch.Tensor]] = None
        self._rollout_observe = (
            torch.compile(self._observe, dynamic=False)
            if sim
            and self._observe_once
            and torch.device(self.device).type == "cuda"
            and any(len(group) > 1 for group in self._observations.values())
            else None
        )
        self._rewards = {name: build(name, reward) for name, reward in config.rewards.items() if sim}
        self._terminations = {
            name: (build(name, end), end.time_out) for name, end in config.terminations.items() if sim
        }
        self._graphs: Dict[Any, Any] = {}  # each observation's and reward's CUDA graph (`EnvConfig.graph_terms`)
        self._graph_terms = False  # within an eager CUDA rollout step of a `graph_terms` config
        self._can_graph_terms = (
            sim and config.graph_terms and self._observe_once and self._rollout_observe is None
        ) and torch.device(self.device).type == "cuda"
        self._rollout_limit = (
            next(iter(config.terminations.values())).step_limit
            if sim
            and config.skip_empty_reset
            and self._observe_once
            and not any(obs.noise for obs in observations)
            and len(config.terminations) == 1
            else None
        )
        self._resets = [build(name, reset) for name, reset in config.resets.items() if sim]
        self._events = [build(name, event) for name, event in config.events.items() if sim]
        self.curriculum = None
        if config.curriculum is not None:
            advance = config.curriculum

            def curriculum(step: int):
                advance(self, step)

            self.curriculum = curriculum
        self._obs: Dict[str, Any] = {}
        if self.sim is not None:  # a real robot's devices read once connected: `connect`, then `reset`
            self.reset_worlds(torch.ones(n, dtype=torch.bool, device=self.device))

    def component(self, cls: Type[C], name: Optional[str] = None) -> C:
        """The component of class `cls` (or a subclass): the only one, else the one named `name`."""
        names = [key for key, value in self._components.items() if isinstance(value, cls)]
        if len(names) != 1 and name not in names:
            raise KeyError(f"{cls.__name__} matches components {names}, not one (or {name!r})")
        return self._components[names[0] if len(names) == 1 else str(name)]

    @cached_property
    def single_observation_space(self) -> gym.spaces.Dict:  # pyright: ignore[reportIncompatibleVariableOverride]
        """A `Box` per observation, shaped as one world's, from a `get_observation` that keeps torch's random state."""
        import torch

        with torch.random.fork_rng([torch.cuda.current_device()] if torch.cuda.is_available() else []):
            obs = self.get_observation()
        spaces = {}
        for key, value in obs.items():
            dtype = np.dtype(str(value.dtype).split(".")[-1])  # torch's or numpy's
            kind, ints = dtype.kind, np.iinfo(dtype) if dtype.kind in "iu" else None
            low, high = (-np.inf, np.inf) if kind == "f" else (0, 1) if ints is None else (ints.min, ints.max)
            spaces[key] = gym.spaces.Box(low, high, tuple(value.shape[1:]), dtype.type)
        return gym.spaces.Dict(spaces)

    @cached_property
    def observation_space(self) -> gym.Space:  # pyright: ignore[reportIncompatibleVariableOverride]
        """`single_observation_space` with a leading `num_envs` axis."""
        return batch_space(self.single_observation_space, self.num_envs)

    @cached_property
    def single_action_space(self) -> gym.spaces.Box:  # pyright: ignore[reportIncompatibleVariableOverride]
        """One world's action, an entry per `action_names` within +-`action_bound`."""
        import torch

        shape = (len(self.action_names),)
        high = np.inf if self.action_bound is None else torch.as_tensor(self.action_bound).expand(shape).cpu().numpy()
        return gym.spaces.Box(-high, high, shape, np.float32)

    @cached_property
    def action_space(self) -> gym.Space:  # pyright: ignore[reportIncompatibleVariableOverride]
        """`single_action_space` with a leading `num_envs` axis."""
        return batch_space(self.single_action_space, self.num_envs)

    def connect(self):
        """Open every device."""
        for device in self.devices.values():
            device.connect()

    def disconnect(self):
        """Release every device."""
        for device in self.devices.values():
            device.disconnect()

    def render(self) -> Any:
        """Each world's picture `(num_envs, H, W, 3)`, uint8, of `config.render`'s camera at the current state."""
        if self._camera is None:
            from robokit.sim import RenderConfig

            camera = RenderConfig(size=(160, 120), fovy=60.0) if self.config.render is None else self.config.render
            self._camera = camera.build(self.sim, self.config.renderer)
        return self._camera.render()

    def close_extras(self, **kwargs: Any):
        """Disconnect, and release the cameras (`cameras` and `render`'s), as gymnasium's `close` asks."""
        self.disconnect()
        for camera in [*self.cameras.values(), *([] if self._camera is None else [self._camera])]:
            camera.close()
        self.cameras, self._camera = {}, None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Seed torch and the sim's randomization with `seed`, if given; reset the worlds `options["reset_mask"]` marks.

        Returns:
            The observation and an empty info.
        """
        import torch

        super().reset(seed=seed)
        if seed is not None:
            torch.manual_seed(seed)
            reseed = getattr(getattr(self, "sim", None), "reseed", None)  # a hand-written Env may have no sim
            if reseed is not None:
                reseed(seed)
        mask = None if options is None else options.get("reset_mask")
        self.reset_worlds(torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if mask is None else mask)
        return self.get_observation(), {}

    def step(self, actions: Any) -> Tuple[Dict[str, Any], Any, Any, Any, Dict[str, Any]]:
        """`send_action`, then `get_observation`.

        Returns:
            The observation, reward, terminated and truncated, and the rest of `send_action`'s report as info.
        """
        info = dict(self.send_action(actions))
        reward, terminated, truncated = info.pop("reward"), info.pop("terminated"), info.pop("truncated")
        return self.get_observation(), reward, terminated, truncated, info

    def _rollout_reset_after(self) -> int:
        """The number of guaranteed reset-free steps, measured from the world's largest episode age."""
        if type(self) is not Env or self._rollout_limit is None:
            return 0
        return max(0, self._rollout_limit - int(self.steps.max()) - 1)

    def _rollout_step(self, action: Any, *, reset: bool = True) -> Tuple[Dict[str, Any], Any, Any, Any]:
        """Return the next observation, reward, episode end and timeout after resetting ended worlds."""
        if type(self) is not Env or self.sim is None:
            _, reward, terminated, truncated, _ = self.step(action)
            done = terminated | truncated
            reward, truncated = reward.clone(), truncated.clone()
            obs, _ = self.reset(options={"reset_mask": done})
            return obs, reward, done, truncated
        self.act(action)
        self._rollout_physics()
        return self._rollout_end(reset)

    def _rollout_physics(self):
        """The sim's step in a rollout, its own Warp graph on a GPU (the solver may stop early)."""
        step = self._rollout_sim_step or self.sim.step
        if self.config.sim_steps == 1:
            step()
        else:
            self._repeat_sim_steps(step)

    def _repeat_sim_steps(self, step: Callable[[], None]):
        """Refresh targets from the held control after each inner step except the last."""
        fn, params = self._action
        driver = self.devices[self.config.actions.device]
        try:
            for interval in range(1, self.config.sim_steps):
                step()
                self.sim_interval = interval
                driver.send_command(fn(self, self.action, **params))
            step()
        finally:
            self.sim_interval = 0

    def _rollout_end(self, reset: bool = True) -> Tuple[Dict[str, Any], Any, Any, Any]:
        """Score the step and, with `reset`, reset ended worlds: the next observation, reward, episode end, timeout."""
        import torch

        if not self._observe_once:  # an observation may change state: observe the step, then again after the resets
            report = self.score()
            done = report["terminated"] | report["truncated"]
            reward, truncated = report["reward"].clone(), report["truncated"].clone()
            self.reset_worlds(done)
            return self.get_observation(), reward, done, truncated
        self._graph_terms = self._can_graph_terms
        report = self._score(metrics=False, check_end=reset)
        if not reset:
            self._obs = self._observe()
        elif self._noise_inputs:
            for value in self._noise_inputs:
                torch.rand_like(value)  # preserve the generator state of the unused pre-reset observation
        terminated, truncated = report["terminated"], report["truncated"]
        reward, done = report["reward"], terminated
        if reset:
            done = terminated | truncated
            reward, truncated = reward.clone(), truncated.clone()
            self._reset_worlds(done)
            if self._rollout_observe is None:
                self._obs = self._observe()
            else:
                self._obs = self._rollout_observe(tuple(torch.rand_like(value) for value in self._noise_inputs or ()))
        self._graph_terms = False
        return self.get_observation(), reward, done, truncated

    def rollout_graph(self, policy: Callable[[], Any], record: Callable[..., None]) -> Optional[Callable[[], None]]:
        """One rollout step as CUDA graphs around the sim's own, or None (CPU, a real robot or a hand-written env).

        Args:
            policy: `policy()`, the action from fixed tensors.
            record: `record(obs, reward, done, timeout)` after the step and the ended worlds' resets.

        Returns:
            step: `step()` replays the policy, physics, scoring, resets and observations (run one eagerly first).
        """
        import torch

        if type(self) is not Env or self.sim is None or torch.device(self.device).type != "cuda":
            return None
        wp.init()  # Warp records on torch's capture stream
        parts = [self.sim, *self._components.values(), *self.sim.parts.values()]
        saved = []
        for x in (self, *parts):
            with contextlib.suppress(TypeError):  # no attributes: a number, a string, an array
                saved.append((x, dict(vars(x))))
        side, graphs, warp_graphs = torch.cuda.Stream(), [], []  # the Warp graphs keep what Warp freed in a capture
        stream = wp.stream_from_torch(side)
        gc.collect()  # as the sim's own captures: no collection may free Warp memory during one
        gc.disable()
        try:
            for body in (lambda: self.act(policy()), lambda: record(*self._rollout_end())):
                graphs.append(graph := torch.cuda.CUDAGraph())
                with torch.cuda.graph(graph, stream=side), wp.ScopedStream(stream, sync_enter=False):
                    mode = wp.CaptureMode.GLOBAL  # (Python 3.8's Warp lacks it, but a sim needs 3.10)
                    wp.capture_begin(stream=stream, external=True, capture_mode=mode)  # pyright: ignore[reportCallIssue]
                    try:
                        body()
                    finally:
                        warp_graphs.append(wp.capture_end(stream=stream))
            new = [f"{type(x).__name__}.{k}" for x, old in saved[1:] for k, v in old.items() if vars(x)[k] is not v]
            reason = f"{', '.join(new)} not updated in place" if new else ""
        except RuntimeError as e:  # e.g. a host copy or sync, which a graph cannot hold
            reason = str(e).splitlines()[0]
        finally:
            gc.enable()
        if reason:
            for x, old in saved:  # back to the state before the capture
                vars(x).update(old)
            logger.info(f"Env.rollout_graph: the step stays eager ({reason})")
            return None

        def step():
            self._sync_weights()
            graphs[0].replay()
            self._rollout_physics()
            graphs[1].replay()

        return step

    def reset_worlds(self, mask: Any):
        """New episodes in the worlds `mask` `(num_envs,)` marks: the resets (sim), then the components' `reset`."""
        self._reset_worlds(mask)
        self._obs = self._observe()

    def _reset_worlds(self, mask: Any):
        import torch

        mask = torch.as_tensor(mask, device=self.device)
        self._frames.clear()
        if self.sim is not None:
            for fn, params in self._resets:
                fn(self, mask, **params)
            if self.config.reset_kinematics:
                self.sim.kinematics()
        self.steps.masked_fill_(mask, 0)
        self.action.masked_fill_(mask[:, None], 0.0)
        self.last_action.masked_fill_(mask[:, None], 0.0)
        self.measurements = {name: device.get_measurement() for name, device in self.devices.items()}
        for reset in self._instance_resets:
            reset(mask)
        self._tick = None

    def get_state(self) -> Dict[str, Any]:
        """A copy, by name, of the per-world tensors the next steps depend on: sim state, counters, parts.

        Returns:
            sim: The sim's `time`, `qpos`, `qvel`, `act`, `qacc_warmstart`, `ctrl` and mocap poses, as `"sim/<field>"`.
            steps, action, last_action: The env's step counters and actions.
            parts: Components' per-world arrays, as `"<name>/<attribute>"`.
        """
        return {name: value.clone() for name, value in self._state().items() if len(value) == self.num_envs}

    def set_state(self, state: Mapping[str, Any]):
        """Copy `get_state`'s `state` in; an array here with `k` times the rows takes each row `k` times in a row."""
        live = self._state()
        for name, value in state.items():
            if name in live and len(live[name]) % len(value) == 0:
                k = len(live[name]) // len(value)
                live[name].copy_(value if k == 1 else value.repeat_interleave(k, 0))
        self.measurements = {name: device.get_measurement() for name, device in self.devices.items()}

    def _state(self) -> Dict[str, Any]:
        """The live tensors `get_state` copies, whatever their rows."""
        import torch

        state = {"steps": self.steps, "action": self.action, "last_action": self.last_action}
        data = getattr(self.sim, "data", None)
        tensors = getattr(data, "torch", data)
        for name in ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "mocap_pos", "mocap_quat"):
            if hasattr(tensors, name) and getattr(tensors, name).numel():  # the fields this sim has
                state[f"sim/{name}"] = getattr(tensors, name)
        items = [
            (f"{key}/{attr}", value) for key, part in self._components.items() for attr, value in vars(part).items()
        ]
        for name, value in items:
            if isinstance(value, wp.array) and value.dtype in (wp.float32, wp.int32):
                value = wp.to_torch(value)
            if isinstance(value, torch.Tensor) and value.ndim:
                state[name] = value
        return state

    def get_observation(self) -> Dict[str, Any]:
        """Each group's observation `(num_envs, ...)` from the last step or reset; `t/<name>`: when it was read."""
        return self._obs

    def send_action(self, action: Any) -> Dict[str, Any]:
        """Send `action`'s targets (`act`), advance `dt` (on a real robot, wait it out), then `score` the step.

        Returns:
            reward: `(num_envs,)`, the rewards' weighted sum times `dt`.
            terminated: `(num_envs,)`, the episodes that ended.
            truncated: `(num_envs,)`, the episodes that timed out.
            rewards: Each reward's mean.
            late: On a real robot, whether the step missed its tick.
        """
        self.act(action)
        report: Dict[str, Any] = {}
        if self.sim is not None:
            if self.config.sim_steps == 1:
                self.sim.step()
            else:
                self._repeat_sim_steps(self.sim.step)
        else:  # wait until `dt` after the last tick
            now = time.monotonic()
            report["late"] = self._tick is not None and now > self._tick + self.dt
            if self._tick is None or report["late"]:
                self._tick = now + self.dt
            time.sleep(max(0.0, self._tick - time.monotonic()))
            self._tick += self.dt
        return {**self.score(), **report}

    def act(self, action: Any):
        """Send `action`'s targets to the action's device, within +-`clip`; `send_action`'s first part."""
        import torch

        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action.ndim != 2 or action.shape[1] != len(self.action_names):
            raise ValueError(f"expected actions (worlds, {len(self.action_names)}), got {tuple(action.shape)}")
        clip = self.config.actions.clip
        self.last_action.copy_(self.action)  # in place, as every state the env keeps: CUDA graphs may replay a step
        self.action.copy_(action if clip is None else action.clamp(-clip, clip))
        fn, params = self._action
        self.devices[self.config.actions.device].send_command(fn(self, self.action, **params))

    def score(self) -> Dict[str, Any]:
        """Read the devices after a step, then score its terminations, rewards, events and observations."""
        return self._score(metrics=True)

    def _score(self, *, metrics: bool, check_end: bool = True) -> Dict[str, Any]:
        import torch

        self._frames.clear()
        self.steps += 1
        self.measurements = {name: device.get_measurement() for name, device in self.devices.items()}
        for step in self._instance_steps:  # right after the devices are read
            step(self)
        never = self._never
        terminated, truncated, reward, rewards = never, never, self._zeros, {}
        if self.sim is not None:
            if check_end:
                for (fn, params), time_out in self._terminations.values():
                    if time_out:
                        truncated = truncated | fn(self, **params).bool()
                    else:
                        terminated = terminated | fn(self, **params).bool()
                self.terminated, self.truncated = terminated, truncated & ~terminated
            else:
                self.terminated = self.truncated = never
            if self._rewards:  # stacked: a few kernels for any number of rewards
                values = torch.stack(
                    [self._term(name, fn, params).float() for name, (fn, params) in self._rewards.items()]
                )
                self._sync_weights()
                self.reward_values = dict(zip(self._rewards, values))  # a termination's flags may be a reward too
                if metrics:
                    rewards = dict(zip(self._rewards, values.mean(1)))
                weighted = torch.nan_to_num(values * self._weights[:, None])
                reward = weighted[0] if len(self._rewards) == 1 else weighted.sum(0)
            if self.config.reward_clip is not None:
                reward = reward.clamp(*self.config.reward_clip)
            self.reward = reward
            for fn, params in self._events:
                fn(self, **params)
        if metrics:
            self._obs = self._observe()
        return {"reward": reward, "terminated": self.terminated if self.sim is not None else never,
                "truncated": self.truncated if self.sim is not None else never, "rewards": rewards}  # fmt: skip

    def _term(self, key: Any, fn: Callable, params: Dict[str, Any]) -> Any:
        """`fn(self, **params)`, as a replay of its CUDA graph in an eager rollout step (`EnvConfig.graph_terms`)."""
        import torch

        if not self._graph_terms or torch.cuda.is_current_stream_capturing():
            return fn(self, **params)
        revision = self.sim.graph_revision
        cached = self._graphs.get(key)
        if cached is None or cached[0] != revision:  # (re)record it: the arrays it read were replaced
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                value = fn(self, **params)
            cached = self._graphs[key] = (revision, graph, value)
        cached[1].replay()
        return cached[2]

    def _sync_weights(self):
        """Copy changed reward weights in place, where a captured step reads them."""
        import torch

        weights = [self.weights[name] for name in self._rewards]
        if weights != self._weight_list:
            self._weights.copy_(torch.tensor(weights) * self.dt)
            self._weight_list = weights

    def _observe(self, draws: Tuple["torch.Tensor", ...] = ()) -> Dict[str, Any]:
        """Each group: a copy of its one function's value, or its functions' values flattened and joined."""
        import torch

        self._frames.clear()  # the state may have changed since an event's picture
        obs = {}
        noise_inputs = [] if self._observe_once and self._noise_inputs is None else None
        i = 0
        for group, fns in self._observations.items():
            values: List[Any] = []
            for j, (fn, params, noise) in enumerate(fns):
                value = self._term((group, j), fn, params)
                if noise:
                    if noise_inputs is not None:
                        noise_inputs.append(torch.empty_like(value))
                    draw = draws[i] if draws else torch.rand_like(value)
                    value = value + noise * (2 * draw - 1)
                    i += 1
                values.append(value)
            # a copy even of one value, which may be state kept in place: a learner keeps each step's observation
            obs[group] = (
                values[0].clone() if len(values) == 1 else torch.cat([v.reshape(self.num_envs, -1) for v in values], 1)
            )
        if noise_inputs is not None:
            self._noise_inputs = noise_inputs
        return obs


def joint_indices(names: Sequence[str], wanted: Sequence[str]) -> np.ndarray:
    """Index of each `wanted` name in `names`, so `q[..., idx]` reorders `q` by name.

    Example:
        >>> joint_indices(["a", "b", "c"], ["c", "a"]).tolist()
        [2, 0]
        >>> joint_indices(["a", "b"], ["z"])
        Traceback (most recent call last):
        ...
        KeyError: "joints missing from ['a', 'b']: ['z']"
    """
    missing = [name for name in wanted if name not in names]
    if missing:
        raise KeyError(f"joints missing from {list(names)}: {missing}")
    return np.array([list(names).index(name) for name in wanted], dtype=np.int64)


def resample(t: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
    """Linearly resample positions `q` `(samples, dofs)` at times `t` `(samples,)` every `dt`, ending on the last one.

    Example:
        >>> t = np.array([0.0, 0.15, 0.3, 1.0])
        >>> q = np.array([[0.0], [1.0], [2.0], [4.0]])
        >>> resample(t, q, 0.25)[:, 0].round(3).tolist()
        [0.0, 1.667, 2.571, 3.286, 4.0]
    """
    t, q = np.asarray(t, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if t.ndim != 1 or q.shape[:1] != t.shape or q.ndim != 2:
        raise ValueError(f"expected t (samples,) and q (samples, dofs), got {t.shape} and {q.shape}")
    if not (np.diff(t) > 0).all():
        raise ValueError("t must be strictly increasing")
    grid = t[0] + dt * np.arange(int(np.ceil((t[-1] - t[0]) / dt - 1e-9)) + 1)
    return np.stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])], axis=1)


__all__ = [
    "Action",
    "Build",
    "Component",
    "Device",
    "Env",
    "EnvConfig",
    "Event",
    "Observation",
    "Policy",
    "Reset",
    "Reward",
    "Scene",
    "Termination",
    "Use",
    "joint_indices",
    "resample",
]
