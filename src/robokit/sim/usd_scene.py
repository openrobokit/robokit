# pyright: reportMissingImports=false
"""USD scenes: a stage as a `mujoco.MjModel` through Newton's importer, so every backend runs it."""

from pathlib import Path
from typing import Any, Union

import mujoco


def load(source: Union[str, Path, Any]) -> mujoco.MjModel:
    """The USD stage `source` as MuJoCo's model: Newton's `add_usd`, then its MuJoCo solver's model.

    Args:
        source: A path or a `Usd.Stage`; its `mjc:*` attributes (MuJoCo's settings) first, then Newton's and PhysX's.

    Example:
        >>> # xdoctest: +REQUIRES(module:newton)
        >>> from pxr import Gf, Usd, UsdGeom, UsdPhysics
        >>> stage = Usd.Stage.CreateInMemory()
        >>> UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        >>> _ = UsdPhysics.Scene.Define(stage, "/physics")
        >>> ball = UsdGeom.Sphere.Define(stage, "/ball")
        >>> ball.CreateRadiusAttr(0.1)
        >>> ball.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
        >>> _ = UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim()), UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
        >>> UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(2.0)
        >>> model = load(stage)
        >>> model.nbody, model.njnt, model.ngeom, float(model.body_mass[1])  # the world, the ball on a free joint
        (2, 1, 1, 2.0)
        >>> data = mujoco.MjData(model)
        >>> mujoco.mj_step(model, data)
        >>> bool(data.qpos[2] < 1)  # falls
        True
    """
    import newton
    from newton.usd import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(source)) if isinstance(source, (str, Path)) else source
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    resolvers = [SchemaResolverMjc(), SchemaResolverNewton(), SchemaResolverPhysx()]
    found = builder.add_usd(stage, schema_resolvers=resolvers)
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    authored = any(prim.GetAttribute("mjc:option:integrator").HasAuthoredValue() for prim in scenes)
    solver = newton.solvers.SolverMuJoCo(
        builder.finalize(device="cpu"),
        use_mujoco_cpu=True,
        kinematic_switchable_roots=False,  # no inactive welds on the free bodies
        integrator=None if authored else "euler",  # MuJoCo's default where the stage is silent, not Newton's
        iterations=found["max_solver_iterations"],  # the scene's, whichever schema gives it
    )
    model = solver.mj_model
    model.opt.timestep = found["physics_dt"] or model.opt.timestep  # Newton passes it to each step instead
    return model


__all__ = ["load"]
