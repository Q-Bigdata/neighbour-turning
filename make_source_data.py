"""Write the Source Data workbook for the figures.

Usage: python make_source_data.py <tables_dir> <sim_cache_dir_or_suppfig2_csv> <out_xlsx>
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarise
import make_figures as mf


def per_fold(D, sp, tag, exp, a, b, W, resp="turn"):
    g = D[(D.species == sp) & (D.tag == tag) & (D.exp == exp) & (D.W == W) & (D.resp == resp)]
    p = g.pivot_table(index=["fold", "fold_label"], columns="model", values="R2")
    if a not in p or b not in p: return pd.DataFrame()
    d = (p[a] - p[b]).rename("delta_R2").reset_index()
    d.insert(0, "contrast", f"{a} - {b}"); d.insert(0, "W_s", W); d.insert(0, "experiment", exp); d.insert(0, "tag", tag); d.insert(0, "species", sp)
    return d


def main(tables, sim_cache, out):
    D = summarise.load(tables)
    cal = pd.read_csv(os.path.join(tables, "calibration_folds.csv"))
    calr = pd.read_csv(os.path.join(tables, "calibration_folds_rev.csv"))
    sheets = {}
    readme = [("Fig1b", "Gain in held-out R2 from neighbour turning beyond configuration and velocities (SVO - SV), per held-out simulated run (grid observation, forward and time-reversed) and per jackdaw flock (forward and reversed); W = 0.4 s."),
              ("Fig1c", "Mean across five held-out runs of SVO - SV for each generator and observation model; W = 0.4 s."),
              ("Fig2a", "Held-out R2 of nested models per jackdaw flock; W = 0.4 s."),
              ("Fig2b", "Gain from neighbour turning beyond each comparator, per flock."),
              ("Fig2c", "Gain over own motion from neighbour turning of rank bands on identical rows, per flock."),
              ("Fig2d", "SVO - SV per flock, forward and time-reversed tracks."),
              ("Fig3", "SVO - SV and C - S per held-out recording, species and response window (turning)."),
              ("Fig4", "Contrasts per held-out recording for every analysis variant and species at each species' headline window (0.4 s for jackdaws, tetras and people; 0.8 s for locusts)."),
              ("SuppFig1", "Calibration matrices of four further contrasts (means across five held-out runs)."),
              ("SuppFig2", "Polarization and group turning rate of one run per generator, every 0.1 s."),
              ("SuppFig3", "SV - B and SVO - SV for speed change per held-out recording, species and window.")]
    dj_path = os.path.join(tables, "jackdaw_dense_joint_results.csv")
    if os.path.isfile(dj_path):
        readme.append(("SuppTab17", "Jackdaw dense frame-by-frame history, causal local-background joint controls and leave-out-Flock-04 refits (W = 0.4 s)."))
    diag_specs = [
        ("diag_densejoint_abs_r2.csv", "SuppTab17_absR2", "Absolute held-out R2 and inner-CV penalties lambda for all jackdaw dense-history models in Supplementary Table 17 and Table 19b."),
        ("diag_sim_dense_results.csv", "SuppTab18_SimDense", "Dense-history and causal-background calibration across all six simulated generators (grid observation, W = 0.4 s; Supplementary Table 18)."),
        ("diag_jackdaw_flock_summary.csv", "SuppTab19_FlockDiag", "Per-flock kinematic, residual and main W = 0.4 s ridge diagnostics across all six deposited jackdaw labels (Supplementary Table 19a)."),
        ("diag_human_eq1_scale.csv", "SuppTab20_HumanEq1", "Dimensionally consistent equation (1) scaling across the nine pedestrian corridor runs and W = 0.4 s rank bands (Supplementary Table 20)."),
    ]
    for fn, sh, desc in diag_specs:
        if os.path.isfile(os.path.join(tables, fn)):
            readme.append((sh, desc))
    sheets["README"] = pd.DataFrame(readme, columns=["sheet", "content"])
    rows = []
    for g in mf.GENS:
        for o, c in [("grid", cal), ("grid_rev", calr)]:
            d = mf.paired(c[(c.gen == g) & (c.obs == o) & (c.W == 0.4)], "SVO", "SV")
            for k, v in d.items(): rows.append(dict(source="simulation", generator=g, observation=o, run=int(k), delta_R2=v))
    for tag, o in [("main", "forward"), ("rev", "reversed")]:
        for k, v in mf.jd_per_flock(D, tag, "main", "SVO", "SV").items():
            rows.append(dict(source="jackdaw", generator="", observation=o, run=k, delta_R2=v))
    sheets["Fig1b"] = pd.DataFrame(rows)
    sheets["Fig1c"] = pd.DataFrame(mf.calib_mat(cal, "SVO", "SV"), index=mf.GENS, columns=mf.OBS).reset_index().rename(columns={"index": "generator"})
    p = mf.jd_per_flock(D, "main", "main", None, None)
    sheets["Fig2a"] = p[["B", "S", "SV", "SVO"]].reset_index()
    comps = [("main", "main", "SVO", "SV"), ("main", "hist", "SHO", "SH"), ("main", "group", "BGO", "BG"),
             ("main", "ranks_nearfar", "BO_far_near", "BO_far"), ("main", "hist", "SFO", "SF"), ("main", "gbm", "PSO", "PS")]
    f2b_parts = [per_fold(D, "jackdaw", t, e, a, b, 0.4) for t, e, a, b in comps]
    if os.path.isfile(dj_path):
        dj = pd.read_csv(dj_path)
        for ctr in ["DenseH9+Near-DenseH9", "DenseH+BG+Near-DenseH+BG"]:
            sub = dj[(dj.label == "Main_std") & (dj.contrast == ctr)]
            if len(sub):
                vals = json.loads(sub.iloc[0]["per_fold"])
                f2b_parts.append(pd.DataFrame([
                    dict(species="jackdaw", tag="main", experiment="dense_joint", W_s=0.4,
                         contrast=ctr, fold=idx, fold_label=fl, delta_R2=float(v))
                    for idx, (fl, v) in enumerate(zip(mf.FLOCKS, vals))
                ]))
    sheets["Fig2b"] = pd.concat(f2b_parts, ignore_index=True)
    sheets["Fig2c"] = pd.concat([per_fold(D, "jackdaw", "main", "ranks", f"BO_{x}", "B", 0.4) for x in ["near", "mid", "far"]])
    sheets["Fig2d"] = pd.concat([per_fold(D, "jackdaw", t, "main", "SVO", "SV", 0.4) for t in ["main", "rev"]])
    f3_parts = []
    he_fp = os.path.join(tables, "diag_human_eq1_scale.csv")
    he = pd.read_csv(he_fp) if os.path.isfile(he_fp) else None
    for sp in mf.SPECIES:
        for W in [0.2, 0.4, 0.8, 1.6]:
            for a, b in [("SVO", "SV"), ("C", "S")]:
                if sp == "human" and he is not None:
                    sub = he[(he.variant == "phys_SV") & (np.isclose(he.W, W)) & (he.contrast == f"{a}-{b}")]
                    if len(sub):
                        vals = json.loads(sub.iloc[0]["per_fold"])
                        f3_parts.append(pd.DataFrame([
                            dict(species="human", tag="phys_SV", experiment="grid", W_s=W,
                                 contrast=f"{a} - {b}", fold=idx, fold_label=f"run_{idx+1:02d}", delta_R2=float(v))
                            for idx, v in enumerate(vals)
                        ]))
                        continue
                f3_parts.append(per_fold(D, sp, "main", "grid", a, b, W))
    sheets["Fig3"] = pd.concat(f3_parts, ignore_index=True)
    f4 = []
    for tag, exp, name in mf.VARIANTS:
        for sp in mf.SPECIES:
            W = mf.HEADR[sp]
            for a, b in [mf.PAIRS_A.get(exp, ("SVO", "SV")), mf.PAIRS_B.get(exp, ("C", "S"))]:
                d = per_fold(D, sp, tag, exp, a, b, W)
                if len(d): d.insert(0, "variant", name); f4.append(d)
    sheets["Fig4"] = pd.concat(f4)
    sf1 = []
    for nm, (a, b) in [("C - S", ("C", "S")), ("SHO - SH", ("SHO", "SH")), ("BGO - BG", ("BGO", "BG"))]:
        m = pd.DataFrame(mf.calib_mat(cal, a, b), index=mf.GENS, columns=mf.OBS).reset_index().rename(columns={"index": "generator"})
        m.insert(0, "contrast", nm); sf1.append(m)
    m = pd.DataFrame(mf.calib_mat(cal, "BO_near", "B") - mf.calib_mat(cal, "BO_far", "B"), index=mf.GENS, columns=mf.OBS).reset_index().rename(columns={"index": "generator"})
    m.insert(0, "contrast", "(BO_near - B) - (BO_far - B)"); sf1.append(m)
    sheets["SuppFig1"] = pd.concat(sf1)
    if os.path.isfile(sim_cache):
        sheets["SuppFig2"] = pd.read_csv(sim_cache, float_precision="round_trip")
    else:
        sf2 = []
        for g in mf.GENS:
            z = np.load(os.path.join(sim_cache, f"{g}_0.npz")); P = z["P"][..., :2]; dt = float(z["dt"])
            v = np.gradient(P, dt, axis=0); u = v / np.linalg.norm(v, axis=-1, keepdims=True)
            pol = np.linalg.norm(u.mean(1), axis=-1); Psi = np.unwrap(np.arctan2(u.mean(1)[:, 1], u.mean(1)[:, 0]))
            lag = int(round(0.2 / dt)); Om = np.r_[np.full(lag, np.nan), (Psi[lag:] - Psi[:-lag]) / (lag * dt)]
            step = int(round(0.1 / dt)); t = np.arange(len(pol)) * dt
            sf2.append(pd.DataFrame(dict(generator=g, time_s=t[::step], polarization=pol[::step], group_turning_rad_s=Om[::step])))
        sheets["SuppFig2"] = pd.concat(sf2)
    sheets["SuppFig3"] = pd.concat([per_fold(D, sp, "main", "grid", a, b, W, resp="speed") for sp in mf.SPECIES for W in [0.2, 0.4, 0.8, 1.6]
                                    for a, b in [("SV", "B"), ("SVO", "SV")]])
    if os.path.isfile(dj_path):
        sheets["SuppTab17"] = pd.read_csv(dj_path)
    for fn, sh, _ in diag_specs:
        p_ = os.path.join(tables, fn)
        if os.path.isfile(p_):
            sheets[sh] = pd.read_csv(p_)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for k, v in sheets.items():
            v.to_excel(xw, sheet_name=k, index=False)
    return {k: len(v) for k, v in sheets.items()}


if __name__ == "__main__":
    print(main(*sys.argv[1:4]))
