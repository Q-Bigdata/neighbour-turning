"""Vectorized jackdaw dense frame-by-frame history + past-only local background joint test,
both 02/03 choices, and complete removal + refit without Flock 04 (W = 0.4 s, identical rows).
Usage: python run_jackdaw_joint.py [tracks_dir] [out_csv] [raw_data_dir]
"""
import os, sys, time, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKS_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tracks")
OUT_CSV = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "jackdaw_dense_joint_results.csv")
DATA_DIR = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "data")
os.makedirs(TRACKS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(os.path.abspath(OUT_CSV)), exist_ok=True)

sys.path.insert(0, HERE)
import standardise, pipeline as pl, pipeline2 as p2, build2, summ

def build_flock_dense(fn, causal_scales=False):
    cfg = build2.DATASETS["jackdaw"]
    z = np.load(fn, allow_pickle=True)
    P = z["P"].astype(float); dt = float(z["dt"])
    T, N = P.shape[:2]
    K = p2.kinematics2(P, dt, cfg["win_s"])
    pos, s, psi, om = K["pos"], K["s"], K["psi"], K["omega"]
    frn, nn = build2.nnd_series(P[..., :2])
    s_all = s[np.isfinite(s)]
    if causal_scales:
        d_ref = build2.expanding_median(frn, nn, T)
        sm = np.array([np.nanmedian(s[f]) if np.isfinite(s[f]).any() else np.nan for f in range(T)])
        s_ref_t = build2.expanding_median(np.arange(T), sm, T)
        vmin_f = cfg["vmin_frac"] * s_ref_t
    else:
        d_ref = np.full(T, float(np.nanmedian(nn)))
        s_med = float(np.median(s_all))
        s_ref_t = np.full(T, s_med)
        vmin_f = np.full(T, cfg["vmin_frac"] * s_med)

    okk = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(s) & (s > vmin_f[:, None])
    # Precompute focal dense-history eligibility: finite pos, psi, om across lags 0..24
    base_fin = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(om)
    dense_lags = np.arange(1, 25)  # 1..24 frames (0.017..0.40 s)
    step = max(1, int(round(cfg["sample_s"] / dt)))
    frames = np.arange(K["win"] + 24, T - 96 - K["win"] - 3, step)

    Wn = 24
    c1 = p2.savgol_coeffs(Wn, 2, deriv=1, delta=dt, pos=Wn // 2, use="dot")
    c2 = p2.savgol_coeffs(Wn, 2, deriv=2, delta=dt, pos=Wn // 2, use="dot")

    f0_list, ii_list, jj_list = [], [], []
    # Vectorized per frame (only ~1000 sampled frames per flock!)
    for f0 in frames:
        foc_ok = okk[f0] & base_fin[f0 - 24 : f0].all(0)
        nb_ok = okk[f0] & okk[f0 - 6] & okk[f0 - 12] & okk[f0 - 24]
        fi = np.nonzero(foc_ok)[0]
        ni = np.nonzero(nb_ok)[0]
        if len(fi) == 0 or len(ni) < 13:
            continue
        Pi = pos[f0, fi]; Pj = pos[f0, ni]
        D = np.linalg.norm(Pi[:, None, :] - Pj[None, :, :], axis=-1)
        D = np.where((fi[:, None] != ni[None, :]) & (D > 0.02 * d_ref[f0]), D, np.inf)
        idx = np.argsort(D, axis=1)[:, :12]
        d12 = D[np.arange(len(fi)), idx[:, 11]]
        good = np.isfinite(d12)
        if not good.any():
            continue
        ii_sel = fi[good]
        jj_sel = ni[idx[good]]  # (m, 12)
        f0_list.append(np.full(len(ii_sel), f0, dtype=np.int32))
        ii_list.append(ii_sel.astype(np.int32))
        jj_list.append(jj_sel.astype(np.int32))

    if not f0_list:
        return None
    f0 = np.concatenate(f0_list)
    ii = np.concatenate(ii_list)
    jj = np.concatenate(jj_list)  # (M, 12)
    j3 = jj[:, :3]; j_mid = jj[:, 3:9]; j_far = jj[:, 9:12]
    M = len(f0)

    # Response W=0.4 s
    fut = K["raw"][f0[:, None] + 1 + np.arange(Wn)[None, :], ii[:, None]]  # (M, 24, 2)
    vf = np.einsum("nwd,w->nd", fut, c1); af = np.einsum("nwd,w->nd", fut, c2)
    sf = np.hypot(vf[:, 0], vf[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        y_turn = (vf[:, 0] * af[:, 1] - vf[:, 1] * af[:, 0]) / sf ** 2
    ok = np.isfinite(y_turn) & (sf > vmin_f[f0])

    # Current B and SV (ranks 1-3)
    dr = d_ref[f0][:, None]; sr = s_ref_t[f0]
    si = s[f0, ii] / sr; omi = om[f0, ii]
    xi = pos[f0, ii, :2]; psii = psi[f0, ii]
    xj = pos[f0[:, None], j3, :2]; psij = psi[f0[:, None], j3]; sj = s[f0[:, None], j3] / sr[:, None]
    rr = xj - xi[:, None, :]; rh = np.hypot(rr[..., 0], rr[..., 1])
    th = pl.wrap(np.arctan2(rr[..., 1], rr[..., 0]) - psii[:, None])
    ph = pl.wrap(psij - psii[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.log(rh / dr); inv = dr / rh
    B_arr = np.c_[omi, omi * si]
    S0_arr = np.hstack([np.sin(th), np.sin(ph), np.sin(th) * g])
    SV_arr = np.hstack([S0_arr, inv * sj * np.sin(ph), inv * sj * np.sin(ph - 2 * th), inv * si[:, None] * np.sin(2 * th)])

    # Dense lags 1..24 for focal om_i and j3 configuration (sin th, sin ph, sin th * ln(r/dr))
    H_dn_cols, SH_dn_cols = [], []
    H_sp_cols, SH_sp_cols = [], []
    for lg in dense_lags:
        ft = f0 - lg
        H_dn_cols.append(om[ft, ii][:, None])
        xit = pos[ft, ii, :2]; psiit = psi[ft, ii]
        xjt = pos[ft[:, None], j3, :2]; psijt = psi[ft[:, None], j3]
        rrt = xjt - xit[:, None, :]; rht = np.hypot(rrt[..., 0], rrt[..., 1])
        tht = pl.wrap(np.arctan2(rrt[..., 1], rrt[..., 0]) - psiit[:, None])
        pht = pl.wrap(psijt - psiit[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            gt = np.log(rht / dr)
        svec = np.hstack([np.sin(tht), np.sin(pht), np.sin(tht) * gt])
        SH_dn_cols.append(svec)
        if lg in (6, 12, 24):
            H_sp_cols.append(om[ft, ii][:, None])
            SH_sp_cols.append(svec)

    H_dn = np.hstack(H_dn_cols); SH_dn = np.hstack(SH_dn_cols)
    H_sp = np.hstack(H_sp_cols); SH_sp = np.hstack(SH_sp_cols)

    # Past-only causal background: G_all (all moving birds excl focal & j3) and G_loc (ranks 4-9) at t and t-0.1,0.2,0.4s
    # Vectorized G_all using sum & count of all moving birds minus focal & j3!
    om_valid = np.where(okk, om, 0.0)
    cnt_all = okk.sum(1)          # (T,)
    sum_all = om_valid.sum(1)     # (T,)
    bg_cols = []
    for lg in [0, 6, 12, 24]:
        ft = f0 - lg
        # subtract focal and j3 if they were in okk[ft]
        sub_ids = np.c_[ii, j3]   # (M, 4)
        in_ok = okk[ft[:, None], sub_ids]
        sub_sum = np.where(in_ok, om[ft[:, None], sub_ids], 0.0).sum(1)
        sub_cnt = in_ok.sum(1)
        rem_cnt = cnt_all[ft] - sub_cnt
        with np.errstate(invalid="ignore", divide="ignore"):
            g_all = np.where(rem_cnt > 0, (sum_all[ft] - sub_sum) / rem_cnt, np.nan)
            g_loc = np.nanmean(om[ft[:, None], j_mid], axis=1)
        bg_cols.extend([g_all[:, None], g_loc[:, None]])
    BG_hist = np.hstack(bg_cols)
    BG0 = BG_hist[:, :2]
    OM_near = om[f0[:, None], j3]
    OM_far = om[f0[:, None], j_far]

    # Common finite mask across ALL blocks
    all_mats = [B_arr, SV_arr, H_dn, SH_dn, BG_hist, OM_near, OM_far]
    for mat in all_mats:
        ok &= np.isfinite(mat).all(1)
    return dict(
        y=y_turn[ok], B=B_arr[ok], SV=SV_arr[ok],
        H_sp=H_sp[ok], SH_sp=SH_sp[ok], H_dn=H_dn[ok], SH_dn=SH_dn[ok],
        BG0=BG0[ok], BG_hist=BG_hist[ok], OM_near=OM_near[ok], OM_far=OM_far[ok]
    )

def eval_config(labs, label, causal_scales=False, strict_inner=False, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    parts = []
    for ti, lab in enumerate(labs):
        fn = os.path.join(TRACKS_DIR, "jackdaw", f"DataS1_flock{lab}.npz")
        d = build_flock_dense(fn, causal_scales=causal_scales)
        d["trial"] = np.full(len(d["y"]), ti, dtype=np.int32)
        parts.append(d)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    trial, y = D["trial"], D["y"]
    ug = np.unique(trial)
    folds = [trial == g for g in ug]
    models = {
        "SV": ["B", "SV"],
        "SVO": ["B", "SV", "OM_near"],
        "SparseH": ["B", "SV", "H_sp", "SH_sp"],
        "SparseH+Near": ["B", "SV", "H_sp", "SH_sp", "OM_near"],
        "DenseH": ["B", "SV", "H_dn", "SH_dn"],
        "DenseH+Near": ["B", "SV", "H_dn", "SH_dn", "OM_near"],
        "DenseH+Far": ["B", "SV", "H_dn", "SH_dn", "OM_far"],
        "DenseH+BG": ["B", "SV", "H_dn", "SH_dn", "BG_hist"],
        "DenseH+BG+Near": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_near"],
        "DenseH+BG+Far": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_far"],
        "DenseH+BG+Far+Near": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_far", "OM_near"],
    }
    Xs = {m: np.hstack([D[b] for b in blks]) for m, blks in models.items()}
    res = {m: [] for m in models}
    for fi, te in enumerate(folds):
        tr = ~te
        ytr, yte = p2.winsor_y(y[tr], y[te], True)
        for m, X in Xs.items():
            par = -np.ones(X.shape[1])
            if not strict_inner:
                fit = p2.fit_ridge(X[tr], ytr, par, groups=trial[tr], lams=lams)
                yh = p2.predict(fit, X[te])
            else:
                gtr = np.unique(trial[tr])
                sc = np.zeros(len(lams))
                for g_in in gtr:
                    ite = (trial[tr] == g_in); itr = ~ite
                    yitr, yite = p2.winsor_y(y[tr][itr], y[tr][ite], True)
                    pp_in = p2.Prep(X[tr][itr], par)
                    A_in = np.c_[np.ones(itr.sum()), pp_in(X[tr][itr])]
                    At_in = np.c_[np.ones(ite.sum()), pp_in(X[tr][ite])]
                    G_in = A_in.T @ A_in; b_in = A_in.T @ yitr; n_in = itr.sum()
                    for li, lm in enumerate(lams):
                        yh_in = At_in @ p2._solve(G_in, b_in, lm, n_in)
                        sc[li] += p2.r2(yite, yh_in)
                best_lam = lams[int(np.argmax(sc))]
                fit = p2.fit_ridge(X[tr], ytr, par, lam=best_lam)
                yh = p2.predict(fit, X[te])
            res[m].append(p2.r2(yte, yh))

    print(f"\n=== {label} (rows={len(y):,}, flocks={labs}, causal={causal_scales}, strict_inner={strict_inner}) ===")
    print("  Absolute R2 means:", {m: round(float(np.mean(v)), 4) for m, v in res.items()})
    contrasts = [
        ("SVO", "SV"),
        ("SparseH+Near", "SparseH"),
        ("DenseH+Near", "DenseH"),
        ("DenseH+Far", "DenseH"),
        ("DenseH+BG+Near", "DenseH+BG"),
        ("DenseH+BG+Far", "DenseH+BG"),
        ("DenseH+BG+Far+Near", "DenseH+BG+Far"),
    ]
    out_rows = []
    for a, b in contrasts:
        d = np.array(res[a]) - np.array(res[b])
        sem = d.std(ddof=1) / np.sqrt(len(d))
        pval = summ.signflip_p(d)
        print(f"  {a:18s} - {b:14s}: {d.mean():+.5f} +- {sem:.5f} ({int((d>0).sum())}/{len(d)}, P={pval:.4f})  per-flock={[round(x,4) for x in d]}")
        out_rows.append(dict(
            label=label, flocks=",".join(labs), causal_scales=causal_scales, strict_inner=strict_inner,
            rows=len(y), folds=len(ug), contrast=f"{a}-{b}",
            mean=float(d.mean()), sem=float(sem), n_pos=int((d>0).sum()), n=len(d),
            p_signflip=float(pval), min=float(d.min()), max=float(d.max()),
            per_fold=json.dumps([round(float(x), 6) for x in d])
        ))
    return out_rows

if __name__ == "__main__":
    t0 = time.time()
    jd_dir = os.path.join(TRACKS_DIR, "jackdaw")
    if not os.path.isfile(os.path.join(jd_dir, "DataS1_flock01.npz")):
        standardise.jackdaw(DATA_DIR, jd_dir)

    # First: exact main + leave-out-04 refit on main rows
    R_main, _ = build2.build("jackdaw", TRACKS_DIR, "main")
    folds_main = p2.folds_by(R_main["trial"], n_max=10)
    sc_m, _, nfin_m = p2.score(R_main, folds_main, "turn", 1, {"SV": ["B", "SV"], "SVO": ["B", "SV", "OM"], "S": ["B", "S0"], "C": ["B", "OF", "OM"]}, 0.4)
    dm = np.array([r["R2_SVO"] - r["R2_SV"] for r in sc_m])
    print(f"Main reproduction (5 flocks): rows={nfin_m:,}, SVO-SV={dm.mean():+.5f} +- {dm.std(ddof=1)/np.sqrt(5):.5f} ({int((dm>0).sum())}/5)")

    keep_no04 = R_main["trial"] != 2
    R_no04 = {k: (v[keep_no04] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(R_main["trial"]) else v) for k, v in R_main.items()}
    folds_no04 = p2.folds_by(R_no04["trial"], n_max=10)
    sc_n4, _, nfin_n4 = p2.score(R_no04, folds_no04, "turn", 1, {"SV": ["B", "SV"], "SVO": ["B", "SV", "OM"], "S": ["B", "S0"], "C": ["B", "OF", "OM"]}, 0.4)
    dn4 = np.array([r["R2_SVO"] - r["R2_SV"] for r in sc_n4])
    dcs4 = np.array([r["R2_C"] - r["R2_S"] for r in sc_n4])
    print(f"Main refit WITHOUT Flock 04 (01,03,05,06): rows={nfin_n4:,}, SVO-SV={dn4.mean():+.5f} +- {dn4.std(ddof=1)/np.sqrt(4):.5f} ({int((dn4>0).sum())}/4, P={summ.signflip_p(dn4):.4f}), per-flock={[round(x,4) for x in dn4]}, C-S={dcs4.mean():+.5f}")

    # Same for j02 without Flock 04
    R_j02, _ = build2.build("jackdaw", TRACKS_DIR, "j02")
    keep_j02_no04 = R_j02["trial"] != 2
    R_j02_n4 = {k: (v[keep_j02_no04] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(R_j02["trial"]) else v) for k, v in R_j02.items()}
    f_j02_n4 = p2.folds_by(R_j02_n4["trial"], n_max=10)
    sc_jn4, _, nfin_jn4 = p2.score(R_j02_n4, f_j02_n4, "turn", 1, {"SV": ["B", "SV"], "SVO": ["B", "SV", "OM"]}, 0.4)
    djn4 = np.array([r["R2_SVO"] - r["R2_SV"] for r in sc_jn4])
    print(f"Alt-02 refit WITHOUT Flock 04 (01,02,05,06): rows={nfin_jn4:,}, SVO-SV={djn4.mean():+.5f} +- {djn4.std(ddof=1)/np.sqrt(4):.5f} ({int((djn4>0).sum())}/4), per-flock={[round(x,4) for x in djn4]}")

    all_rows = []
    all_rows.extend(eval_config(["01","03","04","05","06"], "Main_std", causal_scales=False, strict_inner=False))
    all_rows.extend(eval_config(["01","03","04","05","06"], "Main_std_strict", causal_scales=False, strict_inner=True))
    all_rows.extend(eval_config(["01","03","04","05","06"], "Main_causal_strict", causal_scales=True, strict_inner=True))
    all_rows.extend(eval_config(["01","02","04","05","06"], "Alt02_std", causal_scales=False, strict_inner=False))
    all_rows.extend(eval_config(["01","02","04","05","06"], "Alt02_causal_strict", causal_scales=True, strict_inner=True))
    all_rows.extend(eval_config(["01","03","05","06"], "No04_03_std", causal_scales=False, strict_inner=False))
    all_rows.extend(eval_config(["01","02","05","06"], "No04_02_std", causal_scales=False, strict_inner=False))

    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)
    print(f"\nALL DONE in {time.time() - t0:.1f}s")
