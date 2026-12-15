# AGENTS.md

## CORE (NON-NEGOTIABLE)

1. Simplicity first

- Write the simplest correct code.
- Use straightforward control flow.
- Keep answers and explanations as SHORT and SIMPLE as possible.

2. Validate every change

- Run the narrowest check that proves it; never `make ci` mid-task, full suite once before committing.
- Report the exact command + output. No "should work" without a run log.

3. Function structure

- Prefer fewer, larger functions.
- Do NOT split into many small helper functions.
- Only create a new function when it removes real duplication and still keeps the total function count low.

## Notes

- Use `uv` to run scripts (not `python` or `pip` directly).
- Outputs default to `robokit.assets.RUNS_DIR / <name>` (`~/.robokit/runs`, shared by all worktrees), never a repo `runs/`.
- GPU scripts: find a free GPU first and set `CUDA_VISIBLE_DEVICES`. Visualization scripts with infinite loops need a timeout.
- NVIDIA driver < 580: Warp silently runs on the CPU; use its CUDA 12 wheel (`docs/guide/installation.md#gpu-driver`).
- Pure-text comments and docstrings are one line; multi-line only for lists (1. 2. 3.), `Args:`-style sections and doctests.
- Type hints on function args and return types (except `None`, `Any`, `object`).
- Do NOT add `from __future__ import annotations` to any file.
- `robokit.opt` is general: it imports only `robokit.{opt,utils,types}` and names no robot, sim or costs code (`test_style.py`).
- A task's scene is a `Scene` description: a finished MJCF file, `Scene(path)`, or what its one `build_scene` returns. `Env` simulates it on `EnvConfig.physics` in `num_envs` worlds; builders never read the config.
- Task modules follow `TestStyle.test_task_rules`: one `build_scene` (vary it with `Build(build_scene, **params)`), configs at module level, no lambdas or closures, no private imports between tasks, no unused names. `build_scene(**params)` returns a plain `Scene` of assets: costs sit beside the rewards, data and state in components.
- Do NOT add any Claude/AI attribution or trailers to commit messages.
- Benchmarks hold no algorithm logic: RoboKit runs only src presets and public functions. A benchmark's own data, protocol and scoring live beside its script, not in src.
- Benchmarks and examples build no solver `*Config` or `Stage` and edit no preset; an example may `.add` the term it teaches (`test_style.py`; its `own` list only shrinks).
- A task is a task only: its `EnvConfig`, `build_scene` and env functions; no solving code (`robokit.opt`, IK, planners, SimMPC drivers such as `track`) (`test_style.py`).
- One workflow per application: everything runs its canonical function and preset unchanged; no parallel API, preset variant, helper, preprocessing or postprocessing (`test_style.py`; its `own` lists only shrink).

## Commands

```shell
make install        # uv sync --extra $(PT); PT defaults to pt-cu126
make ci             # format + lint + check + test-all
make format         # uvx ruff format
make lint           # uvx pre-commit run --all-files (ruff, typos, file checks)
make check          # uv run --extra $(PT) pyright
make test           # uv run pytest -m "not torch" && uv run xdoctest robokit
```

Every script runs with a bare `uv run script.py`, no setup first. A script that needs more than the core install declares it in a `# /// script` block (`robokit[...]` from the repo root by path; `test_style.py` checks it). Never tell anyone to `uv sync --extra` before running a script. PyTorch ships only inside the `pt-*` extras.

```shell
uv run script.py           # run (its `# /// script` block, or the project's core env)
uv sync --extra pt-cu126   # tests and pyright only: add torch (pick the variant that matches your env)
uv run pytest .            # test
```

Available variants: `pt-cu126`, `pt-cu118`, `pt-cu128`, `pt-cpu`. Pick the one that matches your CUDA toolkit (or `pt-cpu` if you have no NVIDIA GPU). Most robokit GPU work uses Warp, which brings its own CUDA runtime independent of the torch wheel.

## Testing

- Public functions should have doctests (see `docs/dev.md` for format).
- Pytest: group test cases into a single class per feature. Use `_test_*` helpers to compare results across backends (NumPy/Torch/Warp).
- Use `torch.testing.assert_close` for numerical comparisons.
- A test guarding a fixed bug carries `@pytest.mark.regression("#<PR>")`; delete it only with its code path.
- Add a test only if it catches a bug no other test does: no shape-only, type-only or repeated checks.

## Conventions

### SE(3)

- Quaternion: scalar-first `(q_w, q_x, q_y, q_z)`.
- 7D Pose: translation-first `(x, y, z, q_w, q_x, q_y, q_z)`.
- 6D Twist: translation-first, rotation-second. Velocity in body frame.
- Integration: right multiply - `T_new = T_old * exp(v_body)`.

### Naming

- Transforms: `T_dst_src` (maps `v_src` → `v_dst`). Components: `t_dst_src`, `q_wxyz_dst_src`. Keep `wxyz` in quaternion variable names. Avoid `pose`, `tf`.
- Joint positions: `q`.
- Batched transforms: still `T_dst_src` (no `Ts_` prefix).

### Multi-Candidate Layout

Instance-major order: `output_idx = instance_idx * num_candidates + candidate_idx`.

`warp_utils.repeat` expands instances for candidates; `warp_utils.tile` expands candidates for instances.

## Architecture

Source lives in `src/robokit/`. Key packages:

- **robo** - Robot model loading (URDF), kinematics
- **opt** - Optimization variables and solvers (Warp LM, GD, L-BFGS, multi-candidate)
- **costs** - Cost/constraint terms for optimization (`FrameCost`, limits, smoothness)
- **lie** - SE(3) / SO(3) Lie group operations (NumPy, Warp backends)
- **xform** - Coordinate transform utilities
- **geom** - Geometry utilities (SDF, meshes, convex collision, farthest-point sampling)
- **helpers** - Downstream application helpers: IKSolver, hand-eye calibration (`hand_eye_calibration`), motion planning (`motion_plan`), grasp optimization (`grasp`: `GraspOptimizer`, `generate_grasps`), hand/humanoid retargeting
- **utils** - Assets, tensors, sampling, visualization, profiling, Warp helpers
- **sim** - `Sim` (worlds in MuJoCo's layout as Warp arrays: `data`, `model`, `reset`, scenes, entities, sensors). It is stepped by a backend that `build_sim(model, physics, n)` picks (`"mjwarp"`, `"mujoco"`, `"newton"`, `"physx"`, `"neural"`: a trained `NeuralDynamics`, `build_sim(model, NeuralConfig(dynamics), n)`). The backends (`sim/backends/`) are private: outside `robokit.sim`, use only its `__all__` and import no physics engine (`test_style.py`)
- **env** - `Env`, `Component` (task state), `Device` (where sim and real differ), `Policy`. `Env` is a gymnasium `VectorEnv` that runs a task's `EnvConfig`: its devices, action, observations, rewards, terminations, resets and events, each a function or a method of one of its `components`. It has its `Scene` (the task's assets) and `sim`, the `Scene` simulated (parts by name: `sim.entity`, `sim.contact`), and `reset`, `step`, `render`, `dt`, `action_names`
- **mdp** - Shared functions for `env` tasks (actions, observations, rewards, terminations, resets, events), named by the scene keys they read
- **tasks** - Categorized `EnvConfig`s on any physics backend (`robokit.sim.build_sim`), each with its scene builder and functions; `examples/rl` trains them. `dex.rotate.ROTATE` also runs on the real Sharpa hand (no scene, real devices). `dex.pen_spin` runs on any physics backend (`build_sim`), with ovrtx for its RGB student. `locomotion.g1_lafan1` (all 40 LAFAN1 clips) also trains with `helpers.rl.supermimic`'s world-model learner
- **real** - Real robots: drivers (xArm, Ability Hand, Sharpa Wave, Dexmate Vega-1, RealSense; each clips to its joint limits, caps its speed and `move_to`s a goal), `env` devices. `examples/rl/dex/01_rotate.py deploy` runs a policy on them (also `--sim`)
