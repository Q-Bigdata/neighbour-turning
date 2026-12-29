"""calib2.py -- calibration across known generators and observation models with whole-run holdout.
Usage: python calib2.py <cache_dir> <out_csv> <obs_json> [generators]
obs_json: {"name": {"model": "white|quant|corr|none", "sigma_sw": .., "step_sw": .., "corr_frames": ..}, ...}
with sigma and grid step given as fractions of speed x filter window (s * w), as for the jackdaws."""
import sys, os, json, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as p2
import sim2

GENS = ["state", "state_delay", "state_dist", "common", "change", "copy"]
SEEDS = [0, 1, 2, 3, 4]
WIN_S = 0.15                                  # jackdaw filter window
TAUS = [6, 12, 24]                            # 0.1, 0.2, 0.4 s at 60 Hz
LAGS_S = [0.2, 0.4, 0.8, 1.6]
SAMPLE = 12                                   # every 0.2 s
MODELS = {"B": ["B"], "S": ["B", "S0"], "C": ["B", "OF", "OM"], "SC": ["B", "S0", "OF", "OM"],
          "SV": ["B", "SV"], "SVO": ["B", "SV", "OM"], "SVF": ["B", "SV", "OF"], "BO": ["B", "OM"],
          "SH": ["B", "H", "S0", "SH"], "SHO": ["B", "H", "S0", "SH", "OM"],
          "BG": ["B", "G"], "BGO": ["B", "G", "OM"]}
RANKS = {"B": ["B"], "BO_near": ["B", "OM@0-2"], "BO_far": ["B", "OM@9-11"], "BO_far_near": ["B", "OM@9-11", "OM@0-2"]}


def clean(cache, gen, seed):
    fn = os.path.join(cache, f"{gen}_{seed}.npz")
    if os.path.exists(fn):
        z = np.load(fn); return z["P"], float(z["dt"])
    T_s = 60.0 if gen == "common" else 200.0
    P, dt = sim2.simulate(gen, T_s=T_s, seed=seed)
    np.savez_compressed(fn, P=P, dt=dt); return P, dt


def rows_for(gen, obs, cache):
    rows = []
    for ti, seed in enumerate(SEEDS):
        P, dt = clean(cache, gen, seed)
        if obs.get("reverse"):
            P = P[::-1].copy()                                         # time-reversed tracks
        K0 = p2.kinematics2(P, dt, WIN_S)
        sw = np.nanmedian(K0["s"]) * K0["win"] * dt                    # speed x filter span
        rng = np.random.default_rng(1000 + seed)
        Q = sim2.observe(P, obs["model"], obs.get("sigma_sw", 0.0) * sw, rng,
                         step=obs.get("step_sw", 0.0) * sw if obs.get("step_sw") else None,
                         corr_frames=obs.get("corr_frames", 0.0))
        K = p2.kinematics2(Q, dt, WIN_S)
        lags = [max(5, int(round(x / dt))) for x in LAGS_S]
        T = Q.shape[0]
        frames = np.arange(K["win"] + max(TAUS), T - max(lags) - K["win"] - 3, SAMPLE)
        from build2 import nnd_series
        _, nn = nnd_series(Q[..., :2]); d_ref = float(np.nanmedian(nn))
        vmin = 0.25 * float(np.nanmedian(K["s"]))
        R = p2.build_prims(K, frames, 15, TAUS, lags, vmin, d_ref)
        R["trial"] = np.full(len(R["frame"]), ti); R["d_ref"] = np.full(len(R["frame"]), d_ref)
        R["s_ref"] = np.full(len(R["frame"]), float(np.nanmedian(K["s"]))); R["gturn"] = p2.group_turn(K)[R["frame"]]
        R["nnd_run"] = np.full(len(R["frame"]), d_ref); R["sw_run"] = np.full(len(R["frame"]), sw)
        rows.append(R)
    R = p2.concat(rows); R["is_corridor"] = False
    return R


if __name__ == "__main__":
    cache, out_csv, obs_json = sys.argv[1:4]
    gens = sys.argv[4].split(",") if len(sys.argv) > 4 else GENS
    os.makedirs(cache, exist_ok=True)
    OBS = json.load(open(obs_json))
    out = []
    for gen in gens:
        for oname, obs in OBS.items():
            t0 = time.time()
            R = rows_for(gen, obs, cache)
            folds = [R["trial"] == t for t in np.unique(R["trial"])]          # whole-run holdout
            for W in [0.4, 0.8]:
                li = LAGS_S.index(W)
                for mset, M in [("main", MODELS), ("ranks", RANKS)]:
                    sc, pooled, nfin = p2.score(R, folds, "turn", li, M, W)
                    for r in sc:
                        for m in M:
                            if f"R2_{m}" in r:
                                out.append(dict(gen=gen, obs=oname, W=W, set=mset, fold=r["fold"], model=m, R2=r[f"R2_{m}"],
                                                lam=r[f"lam_{m}"], n_test=r["n_test"], n_common=nfin,
                                                nnd=float(np.unique(R["nnd_run"][R["trial"] == r["fold"]])[0]),
                                                sw=float(np.unique(R["sw_run"][R["trial"] == r["fold"]])[0])))
            print(gen, oname, "rows", len(R["frame"]), f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(out).to_csv(out_csv, index=False)
