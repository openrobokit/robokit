# Optimization

`robokit.opt` solves batched nonlinear optimization problems on the GPU. Variables live on
manifolds. Costs come from `robokit.costs`. IK, motion planning, retargeting, hand-eye
calibration and grasp synthesis build on it.

## Overview

A **solver** keeps a population of candidates per problem. An **optimizer** moves each
candidate. A **sampler** draws tangent noise around them.

```mermaid
flowchart TD
    subgraph Solver
        PS[PopulationSolver]
    end
    subgraph Optimizers
        OPT["(Sparse) LMOptimizer · QPOptimizer · LBFGSOptimizer · GDOptimizer"]
    end
    subgraph Samplers
        SMP["RobertsSampler · GaussianSampler"]
    end
    subgraph Problem
        TASKS["Costs: ResidualCost · GradientCost"]
        VAR["VarValues: container of multiple Var"]
    end
    PS -- builds --> OPT
    PS -- builds --> SMP
    PS -- costs --> TASKS
    OPT -- residuals · Jacobians --> TASKS
    OPT -- tangent steps --> VAR
    SMP -- tangent noise --> VAR
```

One round over the population:

```mermaid
flowchart LR
    subgraph Solver
        direction LR
        N["sample<br/><i>Sampler</i>"] --> U["optimize<br/><i>Optimizer</i>"]
        U --> S["score<br/><i>Cost</i>"] --> K[select]
        K -.next round.-> N
    end
```

- **sample**: a sampler moves each candidate by the last scores, then draws new ones around it.
- **optimize**: the optimizer moves every candidate toward lower cost.
- **score**: the terms cost every candidate.
- **select**: keep the best candidates per problem.

Each method is a schedule over these four. Multi-candidate LM: optimize, score, select.
MPPI: sample, score. ES: sample, score, select.

```python
# docs: hide
import numpy as np
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from robokit.robo import Robot

device = "cpu"
robot = Robot.load(load_robot_description("panda_description"))
q_init = np.mean(robot.spec.actuated_joint_limits, axis=1).astype(np.float32)[None]
from robokit.lie.se3 import SE3Var
from robokit.opt.lbfgs.optimizer import LBFGSOptimizer
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.var_values import VarValues
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.cost import VarKey
from enum import Enum


class Key(Enum):  # a problem's own variables get their own enum
    EE = 0


initial = robot.forward_kinematics(robot.state(q_init))
ee = robot.spec.link_names.index("panda_hand")
target = initial.get_T_world_link(ee)
ee_traj = SE3Var(wp.clone(target))
ee_term = ConfigurationCost(T_world_base_rest=target, base_weight=1.0, include_joints=False, var_key=Key.EE)
cfg = PopulationSolverConfig(stages=[Stage(2, 1, LMOptimizerConfig())])
seed_values = VarValues({VarKey.ROBOT: robot.state(q_init)})
# docs: endhide
state = robot.state(q=q_init)  # a Var leaf
term = FrameCost(robot, frame_index=ee, T_world_target=target)  # a Cost

optimizer = LBFGSOptimizer(terms=[term], device=state.q.device)
values, costs = optimizer.solve(VarValues({VarKey.ROBOT: state}))  # one final cost per returned instance
state = values.get(VarKey.ROBOT)

values = VarValues({VarKey.ROBOT: state, Key.EE: ee_traj})  # co-optimize multiple Vars
values, costs = LBFGSOptimizer(terms=[term, ee_term], device=state.q.device).solve(values)

solver = PopulationSolver(terms=[[term]], config=cfg, device=state.q.device)
best_values, best_costs = solver.solve(seed_values)  # B × num_candidates candidates in, the candidates
# docs: hide
assert np.isfinite(best_costs.numpy()).all()
# docs: endhide
```

## Variables

`Var` is an optimizable value on a manifold, such as joint angles or an SE(3) pose.
`VarValues` maps keys to `Var` instances. Optimizers and terms see it as one variable.

```mermaid
flowchart LR
    OPT[Optimizer] -->|update| VV[VarValues]
    OPT -->|evaluate| TASK[Costs]
    TASK -->|read| VV
    TASK -->|results| OPT
```

Common methods:

- `integrate(delta, out=None)` applies a tangent step. Joint angles add it; poses use `T·exp(δ)`.
- `accept(mask, proposed)` takes the proposed rows where `mask` is set and keeps the rest.
- `invalidate()` marks the `Var` instances as changed and invalidates their caches.

`VarValues` lays out tangent columns in insertion order:

```
tangent columns: [   robot (T=7)   |   ee (T=6)   ]
                     offset=0          offset=7
```

Subclass `VarValues` to give a group its own tangent or sampling rule. For example, one
variable is optimized and the rest follow from it; the tangent then covers only the free one.

## Costs

Costs come from `robokit.costs`; their bases, from `robokit.opt.optimizer`. Both interfaces subclass `Cost`:

| Cost           | Contract                           | Consumed by                 |
| -------------- | ---------------------------------- | --------------------------- |
| `ResidualCost` | residual vector `r` (+ Jacobian)   | LM; GD/LBFGS residual modes |
| `GradientCost` | per-batch scalar cost (+ gradient) | GD/LBFGS                    |

`SparseCost` is a `ResidualCost` with a sparse Jacobian. `EagerCost` is a `ResidualCost` with
hooks for work outside captured CUDA graphs.

A term can implement both. `SmoothnessCost(ResidualCost, GradientCost)` gives residuals and
gradients.

Each term sets `var_key`, the variable it reads. A robot term subclasses `RobotCost`, which sets `var_key` and the
`robot` the IK and motion-plan helpers read.

## Optimizers

Optimizers come from `robokit.opt`. All three share one lifecycle:

```python
# docs: hide
from typing import Optional, Tuple
import warp as wp
from robokit.opt.var_values import VarValues


# docs: endhide
class Optimizer:
    def solve(self, var: VarValues) -> Tuple[VarValues, wp.array]:
        """`reset` then `max_iter` × `step`, in place; returns `var` and one cost per candidate."""

    def reset(self, var: VarValues) -> None: ...
    def step(self, var: VarValues) -> None: ...


# docs: hide
assert callable(Optimizer.solve)
# docs: endhide
```

| Optimizer        | Method                               |
| ---------------- | ------------------------------------ |
| `LMOptimizer`    | Damped Gauss–Newton (Cholesky or CG) |
| `QPOptimizer`    | LM with hard terms as constraints    |
| `LBFGSOptimizer` | Quasi-Newton with line search        |
| `GDOptimizer`    | GD, Adam, or AdamW                   |

One optimization step:

1. Changed `VarValues` invalidate their caches.
2. The optimizer calls each term's `precompute()`, one at a time.
3. Costs compute costs and derivatives, in parallel when enabled.
4. The optimizer updates the values, or accepts or rejects a proposal.

## Samplers

A sampler owns one named variable and one method:

```python
# docs: hide
from typing import Optional, Tuple
import warp as wp
from robokit.opt.var_values import VarValues


# docs: endhide
class Sampler:
    var_key: str

    def reset(self) -> None:
        """Reopen the spread at the start of a solve."""

    def sample(self, var: VarValues, scores: Optional[wp.array]) -> VarValues:
        """Move each candidate by `scores` (its costs, None before any), then draw new ones around it.
        The population handed in is the one that moves; the returned one is the one to score."""


# docs: hide
assert callable(Sampler.sample)
# docs: endhide
```

| Sampler           | Draws                                                    |
| ----------------- | -------------------------------------------------------- |
| `RobertsSampler`  | A low-discrepancy spread; no move                        |
| `GaussianSampler` | Normals around a mean moved by the scores (MPPI, ES)     |
| `ContactSampler`  | A copy with fresh contacts; the better one stays (grasp) |

## Solvers

A solver runs sampler and optimizer configs as a schedule of stages:

```python
# docs: hide
from typing import Optional, Tuple
import warp as wp
from robokit.opt.var_values import VarValues


# docs: endhide
class PopulationSolver:
    def solve(self, var: VarValues) -> Tuple[VarValues, wp.array]:
        """`batch × num_candidates[0]` candidates in; the best per problem and its cost out."""


# docs: hide
assert callable(PopulationSolver.solve)
# docs: endhide
```

Each iteration of `solve`:

1. **sample**, per `Stage.sample_every`: each sampler moves its candidates by the last scores,
   then draws new ones.
2. **optimize**: the stage's optimizer steps every candidate.
3. **score**: the terms, or the score term, cost every candidate.
4. **select**, at each new stage: keep its best `num_candidates` per problem; its optimizer takes
   over.

```python
# docs: hide
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.lm.optimizer import LMOptimizerConfig

lm = LMOptimizerConfig()
# docs: endhide
from robokit.helpers.grasp import ContactSamplerConfig
from robokit.opt.sampler import GaussianSamplerConfig, RobertsSamplerConfig
from robokit.costs.cost import VarKey

roberts = RobertsSamplerConfig(VarKey.ROBOT, scale=0.2)
mppi = GaussianSamplerConfig(VarKey.ROBOT, num_draws=64)
contacts = ContactSamplerConfig()

# multi-candidate LM: Roberts noise spreads 64 candidates at iteration 0, LM steps them, selects narrow 64 → 4 → 1
PopulationSolverConfig(stages=[Stage(6, 64, sample_every=6), Stage(10, 4), Stage(0, 1)], samplers=[roberts])
# MPPI: every iteration moves each candidate by its draws' scores and draws again; a last sample
# after the final score moves it once more, and the solve ends on the moved candidates
PopulationSolverConfig(stages=[Stage(6)], samplers=[mppi])
# grasp LM: every 8 iterations each candidate is joined by a copy with fresh contacts, LM steps both,
# and the next sample keeps the better; the final select picks one of the last pair
PopulationSolverConfig(stages=[Stage(64, 1, lm, sample_every=8)], samplers=[contacts])
# docs: hide
assert contacts.num_draws == 2
# docs: endhide
```

## Fusion

An optimizer can fuse all its terms into one kernel: on CUDA, or on the CPU for a robot's single-frame state. On CUDA
it speeds up single-frame terms such as IK about 2–7x. Turn it on with `fused=True` in the optimizer's config
(`"auto"` runs a problem that can't fuse unfused); the IK and online retargeting helpers use `"auto"` by default (their
`fused`). Each term gives its data from `fused_args` and its residuals and derivatives from `fused_residuals`, built
once a layout and `fused_static`. Declare a field it packs as `Packed`, so the helpers rebuild when it changes.

=== "Minimal"
```py
from enum import Enum
from typing import Callable

import warp as wp

from robokit.opt import VectorVar
from robokit.opt.fused import FusedLayout, FusedCost, entry


class Key(Enum):
    X = 0


@wp.struct
class Args:  # the term's data; none here
    pass


class Rosenbrock(FusedCost):  # r = (1 - x0, 10 (x1 - x0^2))
    var_key = Key.X  # the variable it reads

    def fused_args(self, state: VectorVar, layout: FusedLayout) -> Args:
        return Args()

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        add = layout.add()

        def residuals(args: Args, x: VectorVar.Fused, sums: layout.Sums) -> layout.Sums:
            x0, d0 = entry(x, 0)  # x0, its derivative along this thread's entries
            x1, d1 = entry(x, 1)
            sums = add(sums, x, 1.0 - x0, -d0)  # residual, its derivative
            return add(sums, x, 10.0 * (x1 - x0 * x0), 10.0 * (d1 - 2.0 * x0 * d0))  # chain rule

        return residuals
```
=== "Robot"
```py
from typing import Callable

import warp as wp

from robokit.robo import RobotState
from robokit.opt.fused import FusedLayout, FusedCost
from robokit.robo.fused import link_pose
from robokit.costs.robot_cost import RobotCost


@wp.struct
class Args:
    link: wp.array(dtype=wp.int32)  # the robot links to match
    target: wp.array2d(dtype=wp.vec3)  # each problem's keypoints, one a link
    weight: float


class Retarget(RobotCost, FusedCost):  # r_i = weight (p_i - target_i): link i's position to keypoint i
    def fused_args(self, state: RobotState, layout: FusedLayout) -> Args:
        args = Args()
        args.link, args.target, args.weight = self.link, self.target, self.weight  # set in __init__
        return args

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        add = layout.add()

        def residuals(args: Args, x: RobotState.Fused, sums: layout.Sums) -> layout.Sums:
            for i in range(args.link.shape[0]):
                T, dpos_dq, _ = link_pose(x, args.link[i])  # link i's pose, its position's derivative
                pos = wp.vec3(T[0], T[1], T[2])
                sums = add(sums, x, args.weight * (pos - args.target[x.problem, i]), args.weight * dpos_dq)
            return sums

        return residuals
```

The term's functions:

- `args`: the term's data, a `@wp.struct` from `fused_args` (None: it can't fuse here); the optimizer passes it to
  `residuals`.
- `x` (`VectorVar.Fused`, `RobotState.Fused`): `state` in the kernel. `entry` and `robokit.robo.fused`'s kinematics
  (`link_pose`, `link_points`, ...) read values and their derivatives from it.
- `add(sums, x, r, dr)`, from `layout.add()`: adds residual `r` and its derivative `dr` to `sums`, then returns it.
- `sums` (`layout.Sums`): this thread's rows of JᵀJ and Jᵀr (on the CPU, all of them) and ‖r‖²; the optimizer steps
  from them.
- `fused_accept` (optional): `accept(args, x)`, the term's data updated once a problem takes a step (LM's, in its
  kernel), e.g. a barrier's weight shrunk. The evaluator runs it on one thread a problem.

