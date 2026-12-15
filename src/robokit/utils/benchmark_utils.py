"""Benchmark helpers: time GPU work, record where it ran, keep result rows in CSV files, and run benchmark scripts.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run -m robokit.utils.benchmark_utils <script.py> <config> [args]
"""

import ast
import csv
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union

import numpy as np
import warp as wp


def time_ms(
    fn: Callable[[], Any], iters: int = 10, runs: int = 1, warmup: int = 3, graph: bool = False
) -> Tuple[np.ndarray, Any]:
    """Time `fn` with the GPU synchronized around each run; return each run's mean milliseconds per call and its result.

    Args:
        fn: The work; Warp and torch work on the GPU is waited for, JAX work must block until ready itself.
        iters: Calls per run, timed together (one call per run for per-call times and their percentiles).
        runs: Runs, timed separately.
        warmup: Untimed calls first, for compilation and allocation.
        graph: Capture one call's Warp launches into a CUDA graph and time its replays, without launch overhead.

    Returns:
        ms: (runs,) milliseconds per call.
        result: The last call's return value (with `graph`, the captured call's; replays rewrite its arrays).

    Example:
        >>> x = wp.zeros(1000, dtype=float, device="cpu")
        >>> ms, y = time_ms(lambda: x.fill_(1.0) or x, iters=5, runs=3)
        >>> ms.shape, float(y.numpy()[0])
        ((3,), 1.0)
        >>> bool(time_ms(lambda: time.sleep(0.01), iters=2, warmup=0)[0][0] >= 10.0)
        True
    """
    result = None
    for _ in range(warmup):
        result = fn()
    if graph:
        with wp.ScopedCapture() as capture:
            result = fn()
        captured = capture.graph
        assert captured is not None
        wp.capture_launch(captured)  # the first launch instantiates the graph

    def sync() -> None:  # every device Warp used, and the current one's primary context, which torch and JAX share
        wp.synchronize()
        if wp.is_cuda_available():
            wp.synchronize_device(wp.get_cuda_device())

    ms = np.empty(runs)
    for r in range(runs):
        sync()
        start = time.perf_counter()
        for _ in range(iters):
            if graph:
                wp.capture_launch(captured)
            else:
                result = fn()
        sync()
        ms[r] = (time.perf_counter() - start) / iters * 1e3
    return ms, result


def run_info() -> Dict[str, str]:
    """Where results come from: the GPU (Warp's current CUDA device), CPU, robokit's commit and the UTC date.

    Returns:
        gpu: Warp's current CUDA device, or `none`.
        cpu: The CPU model.
        commit: `ROBOKIT_COMMIT` if set (a copy without git), else git's (`-dirty`: edits outside CSVs) or `unknown`.
        date: The UTC date and minute.

    Example:
        >>> list(run_info())
        ['gpu', 'cpu', 'commit', 'date']
    """
    proc = Path("/proc/cpuinfo")
    lines = proc.read_text().splitlines() if proc.exists() else []
    cpus = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    git = ["git", "-C", str(Path(__file__).parent)]
    sha = subprocess.run([*git, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=False)
    status = [*git, "status", "--porcelain", "-uno", "--", ":/", ":(top,exclude)*.csv"]  # results CSVs don't count
    dirty = subprocess.run(status, capture_output=True, text=True, check=False)
    commit = sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "") if sha.returncode == 0 else "unknown"
    commit = os.environ.get("ROBOKIT_COMMIT", commit)
    return {
        "gpu": wp.get_cuda_device().name if wp.is_cuda_available() else "none",
        "cpu": cpus[0] if cpus else platform.processor() or "unknown",
        "commit": commit,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def read_csv(path: Union[str, Path]) -> List[Dict[str, str]]:
    r"""Read a results CSV's rows as dicts of strings, skipping its `#` comment lines.

    Example:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "results.csv"
        >>> _ = path.write_text("# a note\nmethod,time_ms\nours,1.5\n")
        >>> read_csv(path)
        [{'method': 'ours', 'time_ms': '1.5'}]
    """
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def write_csv(
    path: Union[str, Path], rows: Sequence[Dict[str, Any]], key: Sequence[str] = (), notes: Sequence[str] = ()
) -> None:
    """Save result rows, each stamped with `run_info()`, in place of the file's rows with the same `key`.

    Args:
        path: The CSV, locked while saving; its directory is made if missing; its `#` lines at the top stay.
        rows: The new rows, one dict each; a row's own `gpu`, `cpu`, `commit` or `date` overrides `run_info()`'s.
        key: Columns naming a row (`gpu` may be one); new rows replace old ones with their key in place (empty: all).
        notes: `#` lines for a file without any, such as the settings of the run.

    Example:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "results.csv"
        >>> rows = [{"method": "a", "time_ms": 1.0}, {"method": "b", "time_ms": 2.0}, {"method": "c", "time_ms": 3.0}]
        >>> write_csv(path, rows, key=["method"], notes=["warmup=5"])
        >>> write_csv(path, [{"method": "b", "time_ms": 4.0, "iters": 10}], key=["method"])
        >>> [(r["method"], r["time_ms"], r["iters"]) for r in read_csv(path)]
        [('a', '1.0', ''), ('b', '4.0', '10'), ('c', '3.0', '')]
        >>> path.read_text().splitlines()[:2]
        ['# warmup=5', 'method,time_ms,iters,gpu,cpu,commit,date']
    """
    names = ("gpu", "cpu", "commit", "date")
    info = run_info() if any(k not in row for row in rows for k in names) else {}  # rows may bring their own
    new: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        row = {**row, **{k: v for k, v in info.items() if k not in row}}
        new.setdefault(tuple(str(row[k]) for k in key), []).append(row)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", newline="") as f:
        if os.name == "posix":  # jobs saving to one file at once take turns
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        lines = f.read().splitlines()
        comments = [line for line in lines if line.startswith("#")] or [f"# {note}" for note in notes]
        reader = csv.DictReader(line for line in lines if not line.startswith("#"))
        out = []
        for row in reader:  # an old row stays, or its key's new rows take the first place of that key
            i = tuple(row.get(k, "") for k in key)
            out += [row] if key and i not in new else new.pop(i, [])
        out += [row for group in new.values() for row in group]
        columns = list(dict.fromkeys([*(reader.fieldnames or []), *(c for row in out for c in row)]))
        columns = [c for c in columns if c not in names] + [c for c in names if c in columns]
        f.seek(0)
        f.truncate()
        f.writelines(line + "\n" for line in comments)
        writer = csv.DictWriter(f, columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


def config_names(script: Union[str, Path]) -> List[str]:
    """The keys of a benchmark script's module-level `CONFIGS = {...}` dict, read from its source without running it.

    Example:
        >>> import tempfile
        >>> script = Path(tempfile.mkdtemp()) / "bench.py"
        >>> _ = script.write_text("CONFIGS = {'panda': {'seed': 0}, 'g1': {}}")
        >>> config_names(script)
        ['panda', 'g1']
    """
    body = ast.parse(Path(script).read_text()).body
    pairs = [(n.targets[0], n.value) for n in body if isinstance(n, ast.Assign)]
    pairs += [(n.target, n.value) for n in body if isinstance(n, ast.AnnAssign)]
    dicts = [value for target, value in pairs if isinstance(target, ast.Name) and target.id == "CONFIGS"]
    return [str(k.value) for d in dicts if isinstance(d, ast.Dict) for k in d.keys if isinstance(k, ast.Constant)]


def run(script: Union[str, Path], config: str, *args: str) -> int:
    """Run one of a benchmark script's `CONFIGS` with `uv run`, then add its wall time and exit code to `runs.csv`.

    Example:
        >>> import tempfile
        >>> script = Path(tempfile.mkdtemp()) / "bench.py"
        >>> _ = script.write_text("CONFIGS = {'panda': {}}")
        >>> run(script, "panda", "--seed", "0")
        0
        >>> [(r["config"], r["command"].split("/")[-1], r["exit_code"]) for r in read_csv(script.with_name("runs.csv"))]
        [('panda', 'bench.py panda --seed 0', '0')]
    """
    assert config in config_names(script), f"{script}: `{config}` is not one of its CONFIGS {config_names(script)}"
    start = time.perf_counter()
    code = subprocess.run(["uv", "run", str(script), config, *args], check=False).returncode
    row = {
        "config": config,
        "command": shlex.join([str(script), config, *args]),
        "wall_s": round(time.perf_counter() - start, 1),
        "exit_code": code,
    }
    write_csv(Path(script).with_name("runs.csv"), [row], key=["command", "date"])
    return code


if __name__ == "__main__":
    sys.exit(run(*sys.argv[1:]))
