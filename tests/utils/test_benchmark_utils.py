import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from robokit.utils.benchmark_utils import read_csv, run_info, time_ms, write_csv


class TestBenchmarkUtils:
    def test_time_ms(self) -> None:
        calls = []
        t, n = time_ms(lambda: calls.append(time.sleep(0.002)) or len(calls), iters=3, runs=2, warmup=1)
        assert t.shape == (2,)
        assert len(calls) == n == 7  # the result is the last call's
        assert np.all((t >= 2.0) & (t < 50.0))

    def test_time_ms_graph(self) -> None:
        if not wp.is_cuda_available():
            return
        x = wp.zeros(1000, dtype=float, device="cuda:0")
        t, y = time_ms(lambda: x.fill_(1.0) or x, iters=4, runs=2, graph=True)
        assert t.shape == (2,)
        assert y is x  # the captured call's result
        assert x.numpy().min() == 1.0

    def test_time_ms_waits_for_torch(self) -> None:
        code = (
            "import torch\n"
            "from robokit.utils.benchmark_utils import time_ms\n"
            "a = torch.randn(4096, 4096, device='cuda')\n"
            "print(time_ms(lambda: a @ a, iters=20, warmup=2)[0][0])"
        )
        torch = pytest.importorskip("torch")
        if not (torch.cuda.is_available() and wp.is_cuda_available()):
            pytest.skip("no CUDA")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        assert float(out.split()[-1]) > 0.1  # 137 GFLOP a call: at least 0.1 ms on any GPU, not a launch's time

    def test_write_csv_replaces_rows_by_key(self, tmp_path: Path) -> None:
        path = tmp_path / "out" / "results.csv"
        path.parent.mkdir()
        path.write_text("# how these were run\nrobot,method,time_ms\npanda,a,1.0\npanda,b,2.0\ng1,a,3.0\n")
        write_csv(path, [{"robot": "panda", "method": "b", "time_ms": 4.0, "gpu": "mine"}], key=["robot", "method"])
        rows = read_csv(path)
        assert [(r["robot"], r["method"], r["time_ms"]) for r in rows] == [
            ("panda", "a", "1.0"),
            ("panda", "b", "4.0"),
            ("g1", "a", "3.0"),
        ]
        assert [r["gpu"] for r in rows] == ["", "mine", ""]
        assert rows[1]["commit"] == run_info()["commit"]
        assert path.read_text().startswith("# how these were run\nrobot,method,time_ms,gpu,cpu,commit,date\n")

    def test_write_csv_from_jobs_at_once(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        code = (
            "import sys\n"
            "from robokit.utils.benchmark_utils import write_csv\n"
            "info = {'gpu': '', 'cpu': '', 'commit': '', 'date': ''}\n"
            "for i in range(20):\n"
            "    write_csv(sys.argv[1], [{'job': sys.argv[2], 'i': i, **info}], key=['job', 'i'])"
        )
        jobs = [subprocess.Popen([sys.executable, "-c", code, str(path), str(j)]) for j in range(6)]
        assert all(job.wait() == 0 for job in jobs)
        assert len(read_csv(path)) == 6 * 20

    def test_write_csv_without_key_replaces_all_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        write_csv(path, [{"method": "a", "time_ms": 1.0}])
        write_csv(path, [{"method": "b", "time_ms": 2.0}, {"method": "b", "time_ms": 3.0}])
        assert [(r["method"], r["time_ms"]) for r in read_csv(path)] == [("b", "2.0"), ("b", "3.0")]
