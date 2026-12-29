"""build2.py -- build per-neighbour primitive rows for each dataset and variant.
Usage: python build2.py <tracks_dir> <out_dir> <dataset> <tag>
tags: main, j02 (jackdaw label 02 in place of 03), rev (time-reversed tracks), causal (past-only
d_ref, speed scale and speed threshold), inst (neighbours need only be tracked at t), nofut (no
future-speed condition on the response), front (only neighbours ahead), w05, w2 (filter x0.5, x2)."""
import sys, os, glob, pickle, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
import pipeline2 as p2

TAUS_S = [0.1, 0.2, 0.4]
LAGS_S = [0.2, 0.4, 0.8, 1.6]
JACKDAW_MAIN = ["01", "03", "04", "05", "06"]
JACKDAW_ALT = ["01", "02", "04", "05", "06"]

DATASETS = {
    "jackdaw": dict(win_s=0.15, sample_s=0.05, walls=None, ell=1.0, vmin_frac=0.25, vmin_abs=None,
                    max_frames=None, kmax=22, corridor=None, cap=None),
    "tetra": dict(pattern="tetra/exp*.npz", win_s=0.2, sample_s=0.1, walls=pl.walls_ring(0.0, 0.0, 250.0, 350.0),
                  ell=66.0, vmin_frac=0.25, vmin_abs=None, max_frames=2500, kmax=9, corridor=None, cap=6000),
    "locust": dict(pattern="locust/*.npz", win_s=0.4, sample_s=0.2, walls=None, ell=1.0, vmin_frac=None,
                   vmin_abs=1.0, max_frames=None, kmax=22, corridor=None, cap=None),
    "human": dict(pattern="human/traj_UNI_CORR_500_*.npz", win_s=1.0, sample_s=0.2,
                  walls=pl.walls_box(-99, 99, 0.0, 5.0, use_x=False), ell=0.5, vmin_frac=0.25, vmin_abs=None,
                  max_frames=None, kmax=22, corridor=2.5, cap=25000),
}


def files_for(name, tracks_dir, tag):
    if name == "jackdaw":
        labs = JACKDAW_ALT if tag == "j02" else JACKDAW_MAIN
        return [os.path.join(tracks_dir, "jackdaw", f"DataS1_flock{l}.npz") for l in labs]
    return sorted(glob.glob(os.path.join(tracks_dir, DATASETS[name]["pattern"])))


def nnd_series(P, step=5):
    """Median nearest-neighbour distance at every `step`-th frame (NaN where < 2 present)."""
    fr = np.arange(0, P.shape[0], step); out = np.full(len(fr), np.nan)
    for i, f in enumerate(fr):
        x = P[f]; x = x[np.isfinite(x[:, 0])]
        if len(x) < 2: continue
        D = np.linalg.norm(x[:, None] - x[None], axis=-1); np.fill_diagonal(D, np.inf)
        out[i] = np.median(D.min(1))
    return fr, out


def expanding_median(fr, vals, T):
    """Per-frame median of all sampled values at frames <= t (causal); first value before that."""
    out = np.full(T, np.nan); seen = []
    j = 0
    for t in range(T):
        while j < len(fr) and fr[j] <= t:
            if np.isfinite(vals[j]): seen.append(vals[j])
            j += 1
        if seen: out[t] = np.median(seen)
    first = np.nanmin(np.nonzero(np.isfinite(out))[0]) if np.isfinite(out).any() else 0
    out[:first] = out[first]
    return out


def build(name, tracks_dir, tag="main", seed=0):
    cfg = DATASETS[name]; rng = np.random.default_rng(seed)
    files = files_for(name, tracks_dir, tag)
    rows, meta = [], []
    win_scale = {"w05": 0.5, "w2": 2.0}.get(tag, 1.0)
    for ti, fn in enumerate(files):
        z = np.load(fn, allow_pickle=True); P = z["P"].astype(float); dt = float(z["dt"]) if "dt" in z else 0.04
        state = z["state"] if "state" in z.files else None
        if tag == "rev":
            P = P[::-1].copy(); state = state[::-1].copy() if state is not None else None
        T = P.shape[0]
        K = p2.kinematics2(P, dt, cfg["win_s"] * win_scale)
        taus = [max(1, int(round(x / dt))) for x in TAUS_S]
        lags = [max(5, int(round(x / dt))) for x in LAGS_S]
        frn, nn = nnd_series(P[..., :2])            # horizontal spacing (the geometry used in the features)
        s_all = K["s"][np.isfinite(K["s"])]
        if tag == "causal":
            d_ref = expanding_median(frn, nn, T)
            smed_t = np.full(T, np.nan)
            sm = np.array([np.nanmedian(K["s"][f]) if np.isfinite(K["s"][f]).any() else np.nan for f in range(T)])
            smed_t = expanding_median(np.arange(T), sm, T)
            vmin = cfg["vmin_abs"] if cfg["vmin_abs"] is not None else cfg["vmin_frac"] * smed_t
            s_ref_t = smed_t
        else:
            d_ref = float(np.nanmedian(nn)); s_med = float(np.median(s_all))
            vmin = cfg["vmin_abs"] if cfg["vmin_abs"] is not None else cfg["vmin_frac"] * s_med
            s_ref_t = np.full(T, s_med)
        step = max(1, int(round(cfg["sample_s"] / dt)))
        frames = np.arange(K["win"] + max(taus), T - max(lags) - K["win"] - 3, step)
        if cfg["max_frames"] and len(frames) > cfg["max_frames"]:
            frames = np.sort(rng.choice(frames, cfg["max_frames"], replace=False))
        vmin_scalar = float(np.nanmedian(vmin)) if np.ndim(vmin) else float(vmin)
        R = build_trial(K, frames, cfg, taus, lags, vmin, d_ref, tag, state)
        if R is None: continue
        gt = p2.group_turn(K)
        R["gturn"] = gt[R["frame"]].astype(np.float32)
        R["trial"] = np.full(len(R["frame"]), ti)
        R["d_ref"] = (d_ref[R["frame"]] if np.ndim(d_ref) else np.full(len(R["frame"]), d_ref)).astype(float)
        R["s_ref"] = s_ref_t[R["frame"]].astype(float)
        video = str(z["video"]) if "video" in z.files else os.path.basename(fn)
        meta.append(dict(file=os.path.basename(fn), video=video, dt=dt, T=T, n_ids=P.shape[1], rows=len(R["frame"]),
                         d_ref=float(np.nanmedian(R["d_ref"])), s_ref=float(np.nanmedian(R["s_ref"])), vmin=vmin_scalar,
                         taus=taus, lags=lags, win=int(K["win"]), candidate_frames=int(len(frames))))
        rows.append(R)
    R = p2.concat(rows)
    if cfg["cap"]:
        R = p2.subsample_by(R, cfg["cap"], "trial", seed)
    R["is_corridor"] = cfg["corridor"] is not None
    vids = sorted(set(m["video"] for m in meta)); vmap = {v: i for i, v in enumerate(vids)}
    R["video"] = np.array([vmap[meta[t]["video"]] for t in R["trial"]])
    return R, meta


def build_trial(K, frames, cfg, taus, lags, vmin, d_ref, tag, state):
    return p2.build_prims(K, frames, cfg["kmax"], taus, lags, vmin, d_ref, walls=cfg["walls"], ell=cfg["ell"],
                          corridor=cfg["corridor"], eligibility="inst" if tag == "inst" else "past",
                          front_only=(tag == "front"), motion_state=state, vmin_future=(tag != "nofut"))


if __name__ == "__main__":
    tracks_dir, out_dir, name, tag = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True); t0 = time.time()
    R, meta = build(name, tracks_dir, tag)
    with open(os.path.join(out_dir, f"{name}_{tag}.pkl"), "wb") as f:
        pickle.dump(dict(R=R, meta=meta), f, protocol=4)
    print(name, tag, "rows", len(R["frame"]), "recordings", len(meta), round(time.time() - t0), "s", flush=True)
