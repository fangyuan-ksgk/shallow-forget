"""Benchmark sorting and both exact branch scores. Synthetic rows, one fresh process per measurement."""

import sys, resource, time, os, platform, subprocess
from pathlib import Path
import numpy as np
from prefix_fast import iter_slots

D = Path(__file__).resolve().parent
if len(sys.argv) == 1:
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(D / "benchmark.csv", "w") as f:
        print("A,B,length,seconds,rss_MiB,checksum", file=f)
        for n in (1000, 10000, 100000, 1000000):
            for _ in range(3 if n < 1000000 else 1):
                row = subprocess.check_output(
                    [sys.executable, __file__, str(n)], env=env, text=True
                ).strip()
                print(row, file=f, flush=True)
                print(row, flush=True)
else:
    n = int(sys.argv[1])
    rng = np.random.default_rng(2026)

    def corpus():
        x = rng.integers(0, 50000, (n, 16), dtype=np.int32)
        x[: n // 2, :4] = [11, 23, 17, 55]
        return x

    a = corpus()
    b = corpus()
    start = time.perf_counter()
    checksum = sum(
        float(u["a_branch"].sum() + u["b_branch"].sum()) for _, u in iter_slots(a, b, full=False)
    )
    print(
        f"{n},{n},16,{time.perf_counter()-start:.6f},{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.2f},{checksum:.8f}"
    )
