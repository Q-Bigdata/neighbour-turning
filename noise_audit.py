"""noise_audit.py -- second-difference noise proxy and pre-smoothing diagnostics for every recording.
For independent position errors of s.d. sigma, var(second difference) = 6 sigma^2 and the lag-1 and
lag-2 autocorrelations of the second difference are -2/3 and +1/6. Correlated errors (smoothing,
interpolation) move both autocorrelations towards +1 and make the proxy an underestimate; true
accelerations add to the second difference and make it an overestimate. Only frames where the
individual moves faster than the analysis speed threshold are used.
Usage: python noise_audit.py <tracks_dir> <out_csv>"""
import sys, os, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
from build2 import DATASETS, files_for, nnd_series


def audit(name, fn, cfg):
    z = np.load(fn, allow_pickle=True); P = z["P"].astype(float); dt = float(z["dt"]) if "dt" in z else 0.04
    K = pl.kinematics(P, dt, cfg["win_s"])
    s = K["s"]; smed = np.nanmedian(s)
    vmin = cfg["vmin_abs"] if cfg["vmin_abs"] is not None else cfg["vmin_frac"] * smed
    d2 = P[2:, :, :2] - 2 * P[1:-1, :, :2] + P[:-2, :, :2]            # (T-2, N, 2)
    mov = (s[1:-1] > vmin)
    vals = d2[mov]; vals = vals[np.isfinite(vals).all(-1)]
    mad = np.median(np.abs(vals - np.median(vals, 0)), 0) * 1.4826
    sig = float(np.mean(mad) / np.sqrt(6))
    # lag correlations of the second difference within tracks (moving frames, consecutive)
    r1, r2 = [], []
    for i in range(P.shape[1]):
        for c in range(2):
            x = d2[:, i, c]; m = mov[:, i] & np.isfinite(x)
            if m.sum() < 30: continue
            x = np.where(m, x - np.nanmean(x[m]), np.nan)
            a, b = x[:-1], x[1:]; k = np.isfinite(a) & np.isfinite(b)
            if k.sum() > 20 and np.std(a[k]) > 0 and np.std(b[k]) > 0: r1.append(np.corrcoef(a[k], b[k])[0, 1])
            a, b = x[:-2], x[2:]; k = np.isfinite(a) & np.isfinite(b)
            if k.sum() > 20 and np.std(a[k]) > 0 and np.std(b[k]) > 0: r2.append(np.corrcoef(a[k], b[k])[0, 1])
    _, nn = nnd_series(P[..., :2]); nnd = float(np.nanmedian(nn))
    # grid quantisation: share of coordinates that are whole multiples of the smallest step seen
    xy = P[..., :2][np.isfinite(P[..., :2])]
    q01 = float(np.mean(np.abs(xy * 100 - np.round(xy * 100)) < 1e-6))
    win = K["win"]
    return dict(dataset=name, file=os.path.basename(fn), dt=dt, sigma=sig, nnd=nnd, speed=float(smed),
                filter_s=win * dt, sigma_over_nnd=sig / nnd, sigma_over_sw=sig / (smed * win * dt),
                sigma_over_step=sig / (smed * dt), d2_lag1=float(np.nanmedian(r1)) if r1 else np.nan,
                d2_lag2=float(np.nanmedian(r2)) if r2 else np.nan, frac_on_0p01_grid=q01,
                n_moving=int(mov.sum()))


if __name__ == "__main__":
    tracks_dir, out_csv = sys.argv[1:3]
    rows = []
    for name in ["jackdaw", "tetra", "locust", "human"]:
        cfg = DATASETS[name]
        fl = files_for(name, tracks_dir, "main")
        if name == "jackdaw":
            fl = fl + [os.path.join(tracks_dir, "jackdaw", "DataS1_flock02.npz")]
        for fn in fl:
            rows.append(audit(name, fn, cfg)); print(rows[-1]["file"], flush=True)
    df = pd.DataFrame(rows); df.to_csv(out_csv, index=False)
    g = df[~df.file.str.contains("flock02")].groupby("dataset")
    print(g[["sigma", "nnd", "speed", "filter_s", "sigma_over_nnd", "sigma_over_sw", "d2_lag1", "d2_lag2", "frac_on_0p01_grid"]].median().to_string())
    print(g["sigma_over_nnd"].agg(["min", "max", "count"]).to_string())
