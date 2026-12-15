"""The optimizers reach a variable only through the public members of `Var` and `VarValues`."""

import ast
import pathlib
from typing import List, Set

import robokit.opt


OPT = pathlib.Path(robokit.opt.__file__).parent
VARIABLES = {"var", "state", "x0"}  # host names holding a variable: its public members only
DEVICE_ARGS = {"args", "proposed"}  # host names holding a variable's device args: passed on whole, `_cls` its type


class _Access(ast.NodeVisitor):
    """Every attribute read off a variable, its device args, or (in a kernel or device function) its `var` param."""

    def __init__(self, public: Set[str], path: str):
        self.public, self.path, self.opaque, self.bad = public, path, [set()], []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        params = {a.arg: a.annotation for a in node.args.args}
        # a kernel's `var` is annotated with its args struct (a host one with `VarValues`): opaque, only passed on
        device = {n for n, t in params.items() if n == "var" and t is not None and "Var" not in ast.dump(t)}
        self.opaque.append((self.opaque[-1] - set(params)) | device)
        self.generic_visit(node)
        self.opaque.pop()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name):
            name, attr, where = node.value.id, node.attr, f"{self.path}:{node.lineno} {node.value.id}.{node.attr}"
            if (
                name in self.opaque[-1]
                or (name in DEVICE_ARGS and attr != "_cls")
                or (name in VARIABLES and attr not in self.public)
            ):
                self.bad.append(where)
        self.generic_visit(node)


class TestVarAccess:
    def test_optimizers_use_public_members(self):
        module = ast.parse((OPT / "var_values.py").read_text())
        public = {
            name
            for c in module.body
            if isinstance(c, ast.ClassDef) and c.name in ("Var", "VarValues")
            for n in c.body
            if isinstance(n, (ast.FunctionDef, ast.Assign, ast.AnnAssign))
            for name in (
                [n.name]
                if isinstance(n, ast.FunctionDef)
                else [t.id for t in n.targets]
                if isinstance(n, ast.Assign)
                else [n.target.id]
            )
            if not name.startswith("_")  # its public methods and properties, and its public class attributes
        }
        bad: List[str] = []
        for path in sorted(OPT.rglob("*.py")):
            if path.name != "var_values.py":  # (it defines the variables)
                access = _Access(public, str(path.relative_to(OPT)))
                access.visit(ast.parse(path.read_text()))
                bad += access.bad
        assert not bad, "variables reached past `Var`/`VarValues`:\n" + "\n".join(bad)
