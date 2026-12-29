"""quadratic_residual.py -- residual of the deposited jackdaw positions about a centred quadratic.

Usage: python quadratic_residual.py <tracks_dir> <out_csv>

For each flock label, a quadratic is fitted to every fully observed 15-sample window (0.25 s at 60 Hz) of each
track and the position at the window's centre is compared with the fitted value, for birds moving faster than
2 m/s. The root-mean-square residual is compared with that expected from rounding a smooth path to the 1-cm grid
of the deposit: s.d. 10 mm / sqrt(12) times sqrt(1 - h00), where h00 is the centre weight of the fit."""
import sys, os, glob
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv


def main(tracks_dir, out_csv):
    m = 7
    k = np.arange(-m, m + 1)
    X = np.vstack([np.ones_like(k), k, k ** 2]).T.astype(float)
    pinv = np.linalg.pinv(X)
    w0 = (X @ pinv)[m]
    rows = []
    for f in sorted(glob.glob(os.path.join(tracks_dir, "jackdaw", "*.npz"))):
        z = np.load(f); P = z["P"]; dt = float(z["dt"])
        res = []
        for j in range(P.shape[1]):
            x = P[:, j, :]
            if x.shape[0] < 2 * m + 1:
                continue
            ok = np.all(np.isfinite(x), axis=1)
            okw = swv(ok, 2 * m + 1).all(axis=1)
            if not okw.any():
                continue
            win = swv(x, 2 * m + 1, axis=0)[okw]
            r = win[:, :, m] - np.einsum("tck,k->tc", win, w0)
            v = np.einsum("tck,k->tc", win, pinv[1]) / dt
            res.append(r[np.linalg.norm(v[:, :2], axis=1) > 2.0])
        R = np.vstack(res)
        rows.append(dict(file=os.path.basename(f), dt=dt, n=len(R), rms_mm=1000 * np.sqrt(np.mean(R ** 2)),
                         robust_sd_mm=1000 * 1.4826 * np.median(np.abs(R - np.median(R, axis=0)))))
    sd = 10 / np.sqrt(12)
    out = pd.DataFrame(rows).assign(rounding_sd_mm=sd, rounding_resid_expected_mm=sd * np.sqrt(1 - w0[m]))
    out.to_csv(out_csv, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
