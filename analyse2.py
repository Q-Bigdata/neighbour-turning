"""analyse2.py -- revision-2 comparisons for one dataset and one row variant.
Usage: python analyse2.py <rows_dir> <out_dir> <dataset> <tag> [experiments]
Writes <out_dir>/scores_<dataset>_<tag>.csv (one row per experiment x response x window x fold x
model) and pooled_<dataset>_<tag>.csv (variance-weighted pooled held-out R2)."""
import sys, os, pickle, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as p2

LAGS_S = [0.2, 0.4, 0.8, 1.6]
HEADLINE_W = {"jackdaw": [0.4], "tetra": [0.4], "locust": [0.8], "human": [1.6, 0.4]}

# model sets: every model in a set is scored on identical rows
MAIN = {"B": ["B"], "S": ["B", "S0"], "C": ["B", "OF", "OM"], "SC": ["B", "S0", "OF", "OM"],
        "SV": ["B", "SV"], "SVO": ["B", "SV", "OM"], "SVF": ["B", "SV", "OF"], "SVFO": ["B", "SV", "OF", "OM"],
        "BO": ["B", "OM"], "BF": ["B", "OF"]}
MAIN_SPEED = {k: v for k, v in MAIN.items() if k in ("B", "S", "C", "SC", "SV", "SVO", "SVFO")}
ORIG = {"B": ["B0"], "S": ["B0", "S0"], "C": ["B0", "OF", "OM"], "SC": ["B0", "S0", "OF", "OM"]}
HIST = {"B": ["B"], "BH": ["B", "H"], "BMS": ["B", "MS"], "BMSO": ["B", "MS", "OM"],
        "SH": ["B", "H", "S0", "SH"], "SHO": ["B", "H", "S0", "SH", "OM"],
        "SVH": ["B", "H", "SV"], "SVHO": ["B", "H", "SV", "OM"], "SVHSO": ["B", "H", "SV", "SH", "OM"],
        "SVHS": ["B", "H", "SV", "SH"],
        "SF": ["B", "SF"], "S": ["B", "S0"], "SVO": ["B", "SV", "OM"], "SFO": ["B", "SF", "OM"],
        "EGO": ["B", "EGO"], "SEGO": ["B", "S0", "EGO"], "BO": ["B", "OM"]}
GROUP = {"B": ["B"], "BG": ["B", "G"], "BGO": ["B", "G", "OM"], "BO": ["B", "OM"],
         "SVG": ["B", "SV", "G"], "SVGO": ["B", "SV", "G", "OM"]}
GROUPL = {"B": ["B"], "BGL": ["B", "GL"], "BGLO": ["B", "GL", "OM"], "BO": ["B", "OM"]}
FRONT = {"B": ["B"], "BOf": ["B", "OMf"], "BOb": ["B", "OMb"], "BOfb": ["B", "OMf", "OMb"], "BO": ["B", "OM"]}
THREE_D = {"B": ["B"], "S3": ["B", "S3"], "C3": ["B", "OF3", "OM"], "SC3": ["B", "S3", "OF3", "OM"],
           "S": ["B", "S0"], "C": ["B", "OF", "OM"]}
FD = {"B": ["B"], "S": ["B", "S0"], **{f"C_fd{q}": ["B", f"FD{q}"] for q in range(3)},
      **{f"SC_fd{q}": ["B", "S0", f"FD{q}"] for q in range(3)}}
GBM = {"PB": ["PB"], "PS": ["PB", "PS"], "PSF": ["PB", "PS", "POF"], "PSO": ["PB", "PS", "POM"], "PSFO": ["PB", "PS", "POF", "POM"],
       "PC": ["PB", "POF", "POM"]}


def k_set(rg):
    return {"B": ["B"], "S": ["B", f"S0@{rg}"], "C": ["B", f"OF@{rg}", f"OM@{rg}"], "SC": ["B", f"S0@{rg}", f"OF@{rg}", f"OM@{rg}"],
            "SV": ["B", f"SV@{rg}"], "SVO": ["B", f"SV@{rg}", f"OM@{rg}"], "BO": ["B", f"OM@{rg}"]}


def rank_set(bands):
    m = {"B": ["B"]}
    for nm, rg in bands.items():
        m[f"BO_{nm}"] = ["B", f"OM@{rg}"]; m[f"SV_{nm}"] = ["B", f"SV@{rg}"]; m[f"SVO_{nm}"] = ["B", f"SV@{rg}", f"OM@{rg}"]
        m[f"C_{nm}"] = ["B", f"OF@{rg}", f"OM@{rg}"]; m[f"S_{nm}"] = ["B", f"S0@{rg}"]
    near, far = bands["near"], bands["far"]
    m["BO_far_near"] = ["B", f"OM@{far}", f"OM@{near}"]
    return m


SINGLE = {"B": ["B"], "BO_r1": ["B", "OM@0-0"], "BO_r2": ["B", "OM@1-1"], "BO_r3": ["B", "OM@2-2"], "BO": ["B", "OM"]}


def labels(R, meta, folds):
    out = []
    for te in folds:
        tr = np.unique(R["trial"][te]); out.append("+".join(meta[t]["file"].replace(".npz", "") for t in tr) if len(tr) <= 2 else f"{len(tr)} recordings")
    return out


def run(R, meta, name, tag, exps):
    if name == "locust":
        folds = [R["video"] == v for v in np.unique(R["video"])]
    else:
        folds = p2.folds_by(R["trial"], n_max=10)
    flab = labels(R, meta, folds)
    rows, pooled_rows = [], []

    def go(exp, models, resp, W, **kw):
        li = LAGS_S.index(W)
        t0 = time.time()
        sc, pooled, nfin = p2.score(R, folds, resp, li, models, W, **kw)
        for r in sc:
            for m in models:
                if f"R2_{m}" in r:
                    d = dict(species=name, tag=tag, exp=exp, resp=resp, W=W, fold=r["fold"], fold_label=flab[r["fold"]],
                             model=m, R2=r[f"R2_{m}"], lam=r.get(f"lam_{m}"), n_test=r["n_test"], n_train=r["n_train"],
                             n_common=nfin)
                    if f"coef_{m}" in r: d["coef"] = json.dumps(r[f"coef_{m}"])
                    rows.append(d)
        if pooled["y"]:
            for m in models:
                pooled_rows.append(dict(species=name, tag=tag, exp=exp, resp=resp, W=W, model=m, R2_pooled=p2.pooled_r2(pooled, m),
                                        n_common=nfin))
        print(f"  {exp} {resp} W={W} rows={nfin} {time.time() - t0:.0f}s", flush=True)

    heads = HEADLINE_W[name]
    for exp in exps:
        if exp == "grid":
            for resp, M in [("turn", MAIN), ("speed", MAIN_SPEED)]:
                for W in LAGS_S:
                    go("grid", M, resp, W, keep_coef=["SVO", "BO"] if resp == "turn" else None)
        elif exp == "main":
            for W in heads:
                go("main", MAIN, "turn", W, keep_coef=["SVO", "BO"])
        elif exp == "orig":
            for W in heads:
                go("orig", ORIG, "turn", W, lam=1e-3)
                go("orig_nested", ORIG, "turn", W)
                go("fixed_lam", MAIN, "turn", W, lam=1e-3)
        elif exp == "hist":
            for W in heads: go("hist", HIST, "turn", W, keep_coef=["SHO", "SVHSO"])
        elif exp == "group":
            for W in heads:
                go("group", GROUP, "turn", W)
                if name != "tetra": go("group_local", GROUPL, "turn", W)
        elif exp == "front":
            for W in heads: go("front", FRONT, "turn", W)
        elif exp == "ranks":
            if name == "tetra":
                bands = {"near": "0-2", "far": "4-6"}                   # ranks 1-3 and 5-7: groups of 8 and 10
            else:
                bands = {"near": "0-2", "mid": "9-11", "far": "19-21"}
            for W in heads:
                go("ranks", rank_set(bands), "turn", W)
                if name == "tetra":
                    go("ranks_nearfar", {"B": ["B"], "BO_far": ["B", "OM@4-6"], "BO_far_near": ["B", "OM@4-6", "OM@0-2"]}, "turn", W)
                else:
                    go("ranks_nearfar", {"B": ["B"], "BO_far": ["B", "OM@9-11"], "BO_far_near": ["B", "OM@9-11", "OM@0-2"],
                                          "SV_far": ["B", "SV@9-11"], "SV_far_near": ["B", "SV@9-11", "SV@0-2"]}, "turn", W)
                go("single", SINGLE, "turn", W)
        elif exp == "masks":
            for W in heads:
                # collective turns: top 10 % of group angular speed within each recording
                ev = np.zeros(len(R["frame"]), bool)
                for t in np.unique(R["trial"]):
                    s_ = R["trial"] == t; g = R["gturn"][s_]
                    if np.isfinite(g).sum() > 10: ev[s_] = g >= np.nanquantile(g, 0.9)
                go("collective", MAIN, "turn", W, mask_te=ev)
                # turn onsets: focal turning below its recording's median |omega|
                on = np.zeros(len(R["frame"]), bool)
                for t in np.unique(R["trial"]):
                    s_ = R["trial"] == t; a = np.abs(R["om_i"][s_])
                    on[s_] = a <= np.nanmedian(a)
                go("onset", MAIN, "turn", W, mask_te=on)
                # still neighbours: smallest 20 % of relative motion (train and test)
                q = (R["r"][:, :3] * np.sqrt(R["los"][:, :3] ** 2 + R["E"][:, :3] ** 2)).mean(1) / R["s_i"]
                st = q <= np.nanquantile(q, 0.2)
                go("still", MAIN, "turn", W, mask_te=st, mask_tr=st)
                if name == "locust":
                    cr = (R["state_i"] == 1) & (R["state_nb"] == 1).all(1)
                    go("crawl", MAIN, "turn", W, mask_te=cr, mask_tr=cr)
        elif exp == "null":
            Q, shifted = p2.null_rows(R)
            Rsave = R
            for W in heads:
                li = LAGS_S.index(W)
                sc, pooled, nfin = p2.score(Q, folds, "turn", li, MAIN, W)
                for r in sc:
                    for m in MAIN:
                        if f"R2_{m}" in r:
                            rows.append(dict(species=name, tag=tag, exp="null", resp="turn", W=W, fold=r["fold"], fold_label=flab[r["fold"]],
                                             model=m, R2=r[f"R2_{m}"], lam=r.get(f"lam_{m}"), n_test=r["n_test"], n_train=r["n_train"],
                                             n_common=nfin, frac_shifted=float(shifted.mean())))
        elif exp == "guard":
            for W in heads: go("guard", MAIN, "turn", W, ycol="y_turn_g")
        elif exp == "3d":
            for W in heads: go("3d", THREE_D, "turn", W)
        elif exp == "fd":
            for W in heads: go("fd", FD, "turn", W)
        elif exp == "k":
            for W in heads:
                go("k1", k_set("0-0"), "turn", W)
                go("k5", k_set("0-4"), "turn", W)
        elif exp == "gbm":
            for W in heads[:1]:
                li = LAGS_S.index(W); t0 = time.time()
                for r in p2.gbm_score(R, folds, "turn", li, GBM, W, ntrain=30000):
                    for m in GBM:
                        if f"R2_{m}" in r:
                            rows.append(dict(species=name, tag=tag, exp="gbm", resp="turn", W=W, fold=r["fold"], fold_label=flab[r["fold"]],
                                             model=m, R2=r[f"R2_{m}"], n_test=r["n_test"], iters=r.get(f"iters_{m}")))
                print(f"  gbm {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(pooled_rows)


if __name__ == "__main__":
    rows_dir, out_dir, name, tag = sys.argv[1:5]
    exps = sys.argv[5].split(",") if len(sys.argv) > 5 else ["main"]
    os.makedirs(out_dir, exist_ok=True)
    d = pickle.load(open(os.path.join(rows_dir, f"{name}_{tag}.pkl"), "rb"))
    from build2 import DATASETS
    R = d["R"]
    if DATASETS[name]["cap"]:
        R = p2.subsample_by(R, DATASETS[name]["cap"], "trial", 0)          # per-recording cap (no-op if built with it)
    t0 = time.time()
    df, pdf = run(R, d["meta"], name, tag, exps)
    sfx = "_".join(exps) if len(exps) < 4 else "multi"
    df.to_csv(os.path.join(out_dir, f"scores_{name}_{tag}_{sfx}.csv"), index=False)
    pdf.to_csv(os.path.join(out_dir, f"pooled_{name}_{tag}_{sfx}.csv"), index=False)
    print(name, tag, exps, "done", round(time.time() - t0), "s", flush=True)
