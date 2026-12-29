"""run_all.py -- reproduce every analysis, table and figure of the paper from the public data.

Usage:
    python run_all.py <data_dir> <work_dir>

<data_dir> must hold the deposited files, laid out as listed in input_checksums.sha256:
    jackdaw/DataS1.txt                               (Zenodo record 5007024, Dryad doi:10.5061/dryad.kb8js06)
    tetra/{4,5,8,10}.zip, tetra/metadata.txt           (Zenodo record 5021771, Dryad doi:10.5061/dryad.9m6d2)
    locust/data_recording.mat, locust/data_recording2.mat (Zenodo record 10463065, Dryad doi:10.5061/dryad.n02v6wwzz)
    human/traj_UNI_CORR_500_0{1..9}.txt               (Pedestrian Dynamics Data Archive, doi:10.34735/ped.2013.6)
<work_dir> must be empty and receives tracks/, rows/, sim/, tables/ and figures/.

Steps: (1) check input checksums; (2) standardise tracks; (3) tracking-noise audit and the jackdaw quadratic residual; (4) build rows and run all
empirical analyses (run_batch.py);
(5) calibration on simulated groups; (6) contrasts and fold maps; (7) LaTeX tables; (8) figures; (9) Source Data.
The full run takes several hours on two cores and needs about 12 GB of memory for the pedestrian rows.
Single-threaded linear algebra is used for reproducibility (OMP_NUM_THREADS=1)."""
import hashlib
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")


def run(args):
    args = [os.fspath(arg) for arg in args]
    t0 = time.time()
    print(">>", " ".join(os.path.basename(a) if a.endswith(".py") else a for a in args), flush=True)
    r = subprocess.run([sys.executable, "-B", "-E", "-s", "-X", "utf8", *args], cwd=HERE, env=ENV)
    if r.returncode:
        raise SystemExit(f"step failed ({r.returncode}): {' '.join(args)}")
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def check_inputs(data_dir):
    bad = []
    for line in (HERE / "input_checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, rel = line.split(maxsplit=1)
        p = data_dir / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
            continue
        with p.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            bad.append(f"checksum differs: {rel}")
    if bad:
        raise SystemExit("Input verification failed:\n  " + "\n  ".join(bad))
    print("All required input checksums match.", flush=True)


def prepare_output(work):
    work = Path(work).resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise SystemExit(f"Choose an empty output directory: {work}")
    work.mkdir(parents=True, exist_ok=True)
    return work


def fold_map(rows_dir, out_csv):
    import numpy as np, pandas as pd
    import pipeline2 as p2
    out = []
    for name in ["jackdaw", "tetra", "human", "locust"]:
        fn = os.path.join(rows_dir, f"{name}_main.pkl")
        if not os.path.exists(fn): continue
        d = pickle.load(open(fn, "rb")); R, meta = d["R"], d["meta"]
        folds = [R["video"] == v for v in np.unique(R["video"])] if name == "locust" else p2.folds_by(R["trial"], n_max=10)
        for fi, te in enumerate(folds):
            for t in np.unique(R["trial"][te]):
                out.append(dict(species=name, fold=fi, recording=meta[int(t)]["file"]))
    pd.DataFrame(out).to_csv(out_csv, index=False)


def main(data_dir, work):
    data_dir = Path(data_dir).resolve()
    check_inputs(data_dir)
    work = prepare_output(work)
    tracks, rows, sim, tables, figs = (os.path.join(work, x) for x in ("tracks", "rows", "sim", "tables", "figures"))
    for d in (tracks, rows, sim, tables, figs): os.makedirs(d, exist_ok=True)
    run(["standardise.py", data_dir, tracks, "jackdaw,tetra,human"])
    for mf in ("data_recording.mat", "data_recording2.mat"):          # one file per process: the files are large
        run(["standardise.py", data_dir, tracks, "locust", mf])
    run(["noise_audit.py", tracks, os.path.join(tables, "noise_audit.csv")])
    run(["quadratic_residual.py", tracks, os.path.join(tables, "jackdaw_quadratic_residual.csv")])
    run(["run_batch.py", tracks, rows, tables, os.path.join(tables, "batch_log.txt")])
    run(["calib2.py", sim, os.path.join(tables, "calibration_folds.csv"), os.path.join(HERE, "obs_models.json")])
    run(["calib2.py", sim, os.path.join(tables, "calibration_folds_rev.csv"), os.path.join(HERE, "obs_models_rev.json")])
    run(["summarise.py", tables])
    fold_map(rows, os.path.join(tables, "fold_map.csv"))
    run(["make_tables.py", tables, tracks, os.path.join(tables, "tex")])
    run(["make_figures.py", tables, sim, figs])
    run(["make_source_data.py", tables, sim, os.path.join(work, "Source_Data.xlsx")])
    print("finished; tables in", tables, "and figures in", figs)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); raise SystemExit(1)
    main(sys.argv[1], sys.argv[2])
