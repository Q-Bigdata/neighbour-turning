"""Build rows and run empirical analyses in sequence.

Usage: python run_batch.py <tracks_dir> <rows_dir> <tables_dir> <log>
"""
import sys, os, subprocess, time

tracks, rows, tables, log = map(os.path.abspath, sys.argv[1:5])
here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")

FULL = "grid,main,orig,hist,group,front,ranks,masks,null,guard,fd,k,gbm"
TASKS = [
    ("build", "jackdaw", "main"), ("an", "jackdaw", "main", FULL + ",3d"),
    ("build", "jackdaw", "j02"), ("an", "jackdaw", "j02", "main,hist,group,ranks"),
    ("build", "jackdaw", "rev"), ("an", "jackdaw", "rev", "main,hist"),
    ("build", "jackdaw", "causal"), ("an", "jackdaw", "causal", "main"),
    ("build", "jackdaw", "inst"), ("an", "jackdaw", "inst", "main"),
    ("build", "jackdaw", "nofut"), ("an", "jackdaw", "nofut", "main"),
    ("build", "jackdaw", "w05"), ("an", "jackdaw", "w05", "main"),
    ("build", "jackdaw", "w2"), ("an", "jackdaw", "w2", "main"),
    ("build", "human", "main"), ("an", "human", "main", FULL),
    ("build", "human", "front"), ("an", "human", "front", "main"),
    ("build", "tetra", "main"), ("an", "tetra", "main", FULL),
    ("build", "locust", "main"), ("an", "locust", "main", FULL),
    ("build", "human", "rev"), ("an", "human", "rev", "main"),
    ("build", "tetra", "rev"), ("an", "tetra", "rev", "main"),
    ("build", "locust", "rev"), ("an", "locust", "rev", "main"),
    ("build", "human", "w05"), ("an", "human", "w05", "main"),
    ("build", "human", "w2"), ("an", "human", "w2", "main"),
    ("build", "tetra", "w05"), ("an", "tetra", "w05", "main"),
    ("build", "tetra", "w2"), ("an", "tetra", "w2", "main"),
    ("build", "locust", "w05"), ("an", "locust", "w05", "main"),
    ("build", "locust", "w2"), ("an", "locust", "w2", "main"),
]


def output_files(t):
    if t[0] == "build":
        return [os.path.join(rows, f"{t[1]}_{t[2]}.pkl")]
    exps = t[3].split(","); sfx = "_".join(exps) if len(exps) < 4 else "multi"
    return [os.path.join(tables, f"{prefix}_{t[1]}_{t[2]}_{sfx}.csv") for prefix in ("scores", "pooled")]


with open(log, "a", encoding="utf-8") as L:
    for t in TASKS:
        if all(os.path.isfile(f) and os.path.getsize(f) for f in output_files(t)):
            continue
        t0 = time.time()
        if t[0] == "build":
            cmd = [sys.executable, "-B", "-E", "-s", "-X", "utf8", "build2.py", tracks, rows, t[1], t[2]]
        else:
            cmd = [sys.executable, "-B", "-E", "-s", "-X", "utf8", "analyse2.py", rows, tables, t[1], t[2], t[3]]
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", env=env, cwd=here)
        L.write(f"{time.strftime('%H:%M:%S')} {' '.join(t[:3])} rc={r.returncode} {time.time() - t0:.0f}s\n{r.stdout[-1500:]}\n")
        if r.returncode:
            L.write(r.stderr[-3000:] + "\n")
        L.flush()
        if r.returncode:
            raise SystemExit(f"{' '.join(t[:3])} failed ({r.returncode}). See {log}")
