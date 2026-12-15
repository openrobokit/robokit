# QPOptimizer

[LMOptimizer](lm.md) with hard constraints. Source: `src/robokit/opt/qp/optimizer.py`.

## Overview

A term with `hard = True` is a constraint $\mathbf{h}(\mathbf{x})\le\mathbf{0}$ on its weighted residuals
instead of a cost. Each step minimizes LM's damped model of the other terms, subject to the hard terms'
linearization. It stays within the limits of the first variable that has them (`clamp_limits`, such as a
`RobotState` with `clamp_q_on_integrate` or a `VectorVar` with `limits`):

$$
\begin{aligned}
\min_{\boldsymbol{\delta}}\quad&
\frac12\left\|\mathbf{r}(\mathbf{x})+J\boldsymbol{\delta}\right\|^2
+\frac{\lambda}{2}\left\|\boldsymbol{\delta}\right\|^2 \\
\text{s.t.}\quad&
\mathbf{h}(\mathbf{x})+J_h\boldsymbol{\delta}\le\mathbf{0},\qquad
\mathbf{l}-\mathbf{x}\le\boldsymbol{\delta}\le\mathbf{u}-\mathbf{x}.
\end{aligned}
$$

The hard terms hold to first order, as in [mink](https://github.com/kevinzakka/mink). A curved
constraint, such as a collision distance, can be violated by the step's second-order error, which the
next steps remove. A step past a limit goes through the QP too, which bounds it exactly where LM holds
an entry at its limit. Without hard terms `QPOptimizer` is `LMOptimizer`.

```python
# docs: hide
from robokit.opt.qp.optimizer import QPOptimizerConfig
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost

# docs: endhide
collision = SceneCollisionCost(margin=0.02, penalty="plain")  # residual: margin - distance, inside the margin
collision.hard = True  # keep every sphere at least the margin away
config = QPOptimizerConfig(lm_lambda=1.0)  # any LMOptimizerConfig field, plus constraint_penalty
# docs: hide
assert collision.hard and config.constraint_penalty == 1.0
# docs: endhide
```

Only `QPOptimizer` takes hard terms; the other optimizers raise. It solves the normal equations
densely: `linear_solver="cholesky"`, unfused.

## QP

Each step first solves LM's system, as `LMOptimizer` does. A problem whose step keeps every hard row
`<= 0` to first order takes it, so a step that breaks none costs a check of the hard rows. Otherwise
the func that `solve_qp_func(n, dtype)` builds solves the problem's QP on one thread:

- It uses the dual active-set method of [Goldfarb and Idnani](https://doi.org/10.1007/BF02591962): start from the
  unconstrained minimum and add the most violated constraint until none is.
- Compiled for the problem's size, it keeps a small QP (up to 12 variables in float32) in the thread's registers, and
  a larger one in scratch arrays.
- The steps' QPs run in float32 on CUDA, where float64 runs 1/64 as fast on consumer GPUs, and in float64 on the CPU.
- A QP that rounding leaves breaking a constraint counts as failed: like a step LM can't factor, it takes no step, and
  the damping grows.

`ILQROptimizer` solves its control-limited backward pass with the same func, in float64.

## Acceptance

The cost adds the hard terms' violation, an exact penalty:

$$
\phi(\mathbf{x})=\frac12\|\mathbf{r}(\mathbf{x})\|^2+\mu\sum_i\max\left(h_i(\mathbf{x}),0\right).
$$

$\mu$ starts at `constraint_penalty` and grows to twice the largest multiplier of the hard rows, so
a step that removes violation lowers $\phi$. LM's gain-ratio test then accepts or rejects the step
on $\phi$, with the predicted reduction
$\Delta c_{\mathrm{pred}}+\mu\left(\sum_i\max(h_i,0)-\sum_i\max(h_i+J_{h,i}\boldsymbol{\delta},0)\right)$.
