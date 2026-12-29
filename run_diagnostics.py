"""Diagnostic control suite:
  1. Jackdaw six-label per-flock diagnostics + exact absolute held-out R2 & lambda for Table S17 (Table S19).
  2. Symmetric DenseH9 / DenseH24 / DenseH24+BG calibration on the six simulated generators (grid obs, W=0.4 s; Table S18).
  3. Dimensionally consistent equation (1) scaling check on the nine pedestrian corridor runs (W=0.2-1.6 s; Table S20).
Usage: python run_diagnostics.py [tracks_dir] [results_dir] [out_dir] [sim_cache_dir]
"""
import os, sys, time, json
import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACKS_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CODE_DIR, "tracks")
RES_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CODE_DIR, "results")
RERUN_DIR = sys.argv[3] if len(sys.argv) > 3 else os.path.join(CODE_DIR, "results")
SIM_CACHE = sys.argv[4] if len(sys.argv) > 4 else os.path.join(RERUN_DIR, "sim_cache")
os.makedirs(RERUN_DIR, exist_ok=True)
os.makedirs(SIM_CACHE, exist_ok=True)

sys.path.insert(0, CODE_DIR)
import pipeline as pl
import pipeline2 as p2
import build2
import sim2
import calib2
import summ

LAMS_EXT = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def build_dense_from_P(P, dt, sample_s=0.05, win_s=0.15, vmin_frac=0.25, W_s=0.4, dense9_max_lag=8):
    """Vectorized dense-history + causal local-background builder (identical to run_jackdaw_joint.py)."""
    T, N = P.shape[:2]
    K = p2.kinematics2(P, dt, win_s)
    pos, s, psi, om = K["pos"], K["s"], K["psi"], K["omega"]
    frn, nn = build2.nnd_series(P[..., :2])
    s_all = s[np.isfinite(s)]
    d_ref = np.full(T, float(np.nanmedian(nn)))
    s_med = float(np.median(s_all))
    s_ref_t = np.full(T, s_med)
    vmin_f = np.full(T, vmin_frac * s_med)

    okk = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(s) & (s > vmin_f[:, None])
    base_fin = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(om)
    dense_lags = np.arange(1, 25)  # 1..24 frames (0.017..0.40 s at 60 Hz)
    step = max(1, int(round(sample_s / dt)))
    max_lag_resp = max(5, int(round(1.6 / dt)))
    frames = np.arange(K["win"] + 24, T - max_lag_resp - K["win"] - 3, step)

    Wn = max(5, int(round(W_s / dt)))
    c1 = p2.savgol_coeffs(Wn, 2, deriv=1, delta=dt, pos=Wn // 2, use="dot")
    c2 = p2.savgol_coeffs(Wn, 2, deriv=2, delta=dt, pos=Wn // 2, use="dot")

    f0_list, ii_list, jj_list = [], [], []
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
        jj_sel = ni[idx[good]]
        f0_list.append(np.full(len(ii_sel), f0, dtype=np.int32))
        ii_list.append(ii_sel.astype(np.int32))
        jj_list.append(jj_sel.astype(np.int32))

    if not f0_list:
        return None
    f0 = np.concatenate(f0_list)
    ii = np.concatenate(ii_list)
    jj = np.concatenate(jj_list)
    j3 = jj[:, :3]; j_mid = jj[:, 3:9]; j_far = jj[:, 9:12]

    fut = K["raw"][f0[:, None] + 1 + np.arange(Wn)[None, :], ii[:, None]]
    vf = np.einsum("nwd,w->nd", fut, c1); af = np.einsum("nwd,w->nd", fut, c2)
    sf = np.hypot(vf[:, 0], vf[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        y_turn = (vf[:, 0] * af[:, 1] - vf[:, 1] * af[:, 0]) / sf ** 2
    ok = np.isfinite(y_turn) & (sf > vmin_f[f0])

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

    H_dn_cols, SH_dn_cols = [], []
    H_9_cols, SH_9_cols = [], []
    H_sp_cols, SH_sp_cols = [], []
    for lg in dense_lags:
        ft = f0 - lg
        om_ft = om[ft, ii][:, None]
        H_dn_cols.append(om_ft)
        xit = pos[ft, ii, :2]; psiit = psi[ft, ii]
        xjt = pos[ft[:, None], j3, :2]; psijt = psi[ft[:, None], j3]
        rrt = xjt - xit[:, None, :]; rht = np.hypot(rrt[..., 0], rrt[..., 1])
        tht = pl.wrap(np.arctan2(rrt[..., 1], rrt[..., 0]) - psiit[:, None])
        pht = pl.wrap(psijt - psiit[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            gt = np.log(rht / dr)
        svec = np.hstack([np.sin(tht), np.sin(pht), np.sin(tht) * gt])
        SH_dn_cols.append(svec)
        if lg <= dense9_max_lag:
            H_9_cols.append(om_ft)
            SH_9_cols.append(svec)
        if lg in (6, 12, 24):
            H_sp_cols.append(om_ft)
            SH_sp_cols.append(svec)

    H_dn = np.hstack(H_dn_cols); SH_dn = np.hstack(SH_dn_cols)
    H_9 = np.hstack(H_9_cols); SH_9 = np.hstack(SH_9_cols)
    H_sp = np.hstack(H_sp_cols); SH_sp = np.hstack(SH_sp_cols)

    om_valid = np.where(okk, om, 0.0)
    cnt_all = okk.sum(1)
    sum_all = om_valid.sum(1)
    bg_cols = []
    for lg in [0, 6, 12, 24]:
        ft = f0 - lg
        sub_ids = np.c_[ii, j3]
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

    all_mats = [B_arr, SV_arr, H_dn, SH_dn, BG_hist, OM_near, OM_far]
    for mat in all_mats:
        ok &= np.isfinite(mat).all(1)
    return dict(
        y=y_turn[ok], B=B_arr[ok], SV=SV_arr[ok],
        H_sp=H_sp[ok], SH_sp=SH_sp[ok],
        H_9=H_9[ok], SH_9=SH_9[ok],
        H_dn=H_dn[ok], SH_dn=SH_dn[ok],
        BG0=BG0[ok], BG_hist=BG_hist[ok], OM_near=OM_near[ok], OM_far=OM_far[ok]
    )


def eval_dense_models(parts, labels, lams=LAMS_EXT):
    """Exact Gram-matrix sliced evaluation (mathematically identical to calling p2.fit_ridge per model)."""
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    trial, y = D["trial"], D["y"]
    ug = np.unique(trial)
    folds = [trial == g for g in ug]
    # Note: H_9/SH_9 are strict prefixes of H_dn/SH_dn, and BG0 is strict prefix of BG_hist!
    # Build one master block matrix [B, SV, H_dn, SH_dn, BG_hist, OM_near, OM_far] and index slices.
    block_order = ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_near", "OM_far"]
    offsets = {}
    cur = 1  # col 0 is intercept
    for b in block_order:
        w = D[b].shape[1]
        offsets[b] = (cur, cur + w)
        cur += w
    n_h9 = D["H_9"].shape[1]
    n_sh9 = D["SH_9"].shape[1]
    # SparseH lags are 6, 12, 24 (0-based lag indices 5, 11, 23 in H_dn; each lag in SH_dn has 9 cols)
    h_sp_idx = [offsets["H_dn"][0] + i for i in (5, 11, 23)]
    sh_sp_idx = [offsets["SH_dn"][0] + i * 9 + c for i in (5, 11, 23) for c in range(9)]
    h9_idx = list(range(offsets["H_dn"][0], offsets["H_dn"][0] + n_h9))
    sh9_idx = list(range(offsets["SH_dn"][0], offsets["SH_dn"][0] + n_sh9))
    bg0_idx = [offsets["BG_hist"][0], offsets["BG_hist"][0] + 1]

    def bidx(name):
        if name == "H_sp": return h_sp_idx
        if name == "SH_sp": return sh_sp_idx
        if name == "H_9": return h9_idx
        if name == "SH_9": return sh9_idx
        if name == "BG0": return bg0_idx
        a, b = offsets[name]
        return list(range(a, b))

    models = {
        "B": ["B"],
        "SV": ["B", "SV"],
        "SVO": ["B", "SV", "OM_near"],
        "SparseH": ["B", "SV", "H_sp", "SH_sp"],
        "SparseH+Near": ["B", "SV", "H_sp", "SH_sp", "OM_near"],
        "SparseH+BG0": ["B", "SV", "H_sp", "SH_sp", "BG0"],
        "SparseH+BG0+Near": ["B", "SV", "H_sp", "SH_sp", "BG0", "OM_near"],
        "DenseH9": ["B", "SV", "H_9", "SH_9"],
        "DenseH9+Near": ["B", "SV", "H_9", "SH_9", "OM_near"],
        "DenseH24": ["B", "SV", "H_dn", "SH_dn"],
        "DenseH24+Near": ["B", "SV", "H_dn", "SH_dn", "OM_near"],
        "DenseH24+Far": ["B", "SV", "H_dn", "SH_dn", "OM_far"],
        "DenseH24+BG": ["B", "SV", "H_dn", "SH_dn", "BG_hist"],
        "DenseH24+BG+Near": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_near"],
        "DenseH24+BG+Far": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_far"],
        "DenseH24+BG+Far+Near": ["B", "SV", "H_dn", "SH_dn", "BG_hist", "OM_far", "OM_near"],
    }
    m_cols = {m: np.array([0] + [c for b in blks for c in bidx(b)], dtype=np.intp) for m, blks in models.items()}
    X_master = np.hstack([D[b] for b in block_order])
    par_master = -np.ones(X_master.shape[1])

    r2_res = {m: [] for m in models}
    lam_res = {m: [] for m in models}
    n_test_list = []
    for fi, te in enumerate(folds):
        tr = ~te
        n_test_list.append(int(te.sum()))
        ytr, yte = p2.winsor_y(y[tr], y[te], True)
        pp = p2.Prep(X_master[tr], par_master)
        A1 = np.c_[np.ones(tr.sum()), pp(X_master[tr])]
        Ate = np.c_[np.ones(te.sum()), pp(X_master[te])]
        G_all = A1.T @ A1
        b_all = A1.T @ ytr
        n_tr = len(ytr)

        g_tr = trial[tr]
        ug_tr = np.unique(g_tr)
        parts_in = [[g] for g in ug_tr] if len(ug_tr) <= 4 else np.array_split(np.random.default_rng(0).permutation(ug_tr), 4)
        in_data = []
        for p in parts_in:
            ite = np.isin(g_tr, p)
            At = A1[ite]; yt = ytr[ite]
            in_data.append((At, yt, G_all - At.T @ At, b_all - At.T @ yt, n_tr - int(ite.sum()), float(np.sum((yt - yt.mean()) ** 2))))

        for m, cols in m_cols.items():
            sc = np.zeros(len(lams))
            for At, yt, Gtr_all, btr_all, ntr_in, sst in in_data:
                Gtr = Gtr_all[np.ix_(cols, cols)]
                btr = btr_all[cols]
                At_m = At[:, cols]
                for li, lm in enumerate(lams):
                    yh_in = At_m @ p2._solve(Gtr, btr, lm, ntr_in)
                    sc[li] += 1.0 - float(np.sum((yt - yh_in) ** 2)) / sst
            best_lam = lams[int(np.argmax(sc))]
            w = p2._solve(G_all[np.ix_(cols, cols)], b_all[cols], best_lam, n_tr)
            yh = Ate[:, cols] @ w
            r2_res[m].append(float(p2.r2(yte, yh)))
            lam_res[m].append(float(best_lam))
    return r2_res, lam_res, n_test_list, len(y), {m: len(cols) - 1 for m, cols in m_cols.items()}


def run_jackdaw_diagnostics():
    print("\n" + "=" * 72)
    print("JACKDAW DIAGNOSTICS: JACKDAW PER-FLOCK DIAGNOSTICS & TABLE S17 ABSOLUTE R2")
    print("=" * 72)
    best_lag9 = 9  # verified exact match to Table S17 DenseH9+Near-DenseH9 = 0.00981

    # Build each flock's dense array ONCE, then slice for Main_std and No04_03_std
    flock_cache = {}
    for lab in ["01", "03", "04", "05", "06"]:
        fn = os.path.join(TRACKS_DIR, "jackdaw", f"DataS1_flock{lab}.npz")
        z = np.load(fn, allow_pickle=True)
        flock_cache[lab] = build_dense_from_P(z["P"].astype(float), float(z["dt"]), dense9_max_lag=best_lag9)

    abs_rows = []
    for cfg_name, labs in [("Main_std", ["01", "03", "04", "05", "06"]),
                           ("No04_03_std", ["01", "03", "05", "06"])]:
        parts = []
        for ti, lab in enumerate(labs):
            d = dict(flock_cache[lab])
            d["trial"] = np.full(len(d["y"]), ti, dtype=np.int32)
            parts.append(d)
        r2_res, lam_res, n_test_list, n_rows, p_dims = eval_dense_models(parts, labs)
        if cfg_name == "Main_std":
            d9 = np.array(r2_res["DenseH9+Near"]) - np.array(r2_res["DenseH9"])
            d24 = np.array(r2_res["DenseH24+Near"]) - np.array(r2_res["DenseH24"])
            print(f"  [ASSERT] Main_std DenseH9+Near-DenseH9 = {d9.mean():.5f} (ref 0.00981), DenseH24+Near-DenseH24 = {d24.mean():.5f} (ref 0.03241)")
            assert abs(d9.mean() - 0.00981) < 1e-4 and abs(d24.mean() - 0.03241) < 1e-4
        print(f"\n  Absolute R2 ({cfg_name}, rows={n_rows:,}, flocks={labs}):")
        for m, vals in r2_res.items():
            arr = np.array(vals)
            sem = float(arr.std(ddof=1) / np.sqrt(len(arr)))
            print(f"    {m:22s} (p={p_dims[m]:3d}): mean={arr.mean():.4f} +- {sem:.4f}  per_flock={[round(x,4) for x in vals]}  lams={lam_res[m]}")
            row = dict(
                config=cfg_name, flocks=",".join(labs), rows=n_rows, model=m, n_features=p_dims[m],
                mean_R2=float(arr.mean()), sem_R2=sem, min_R2=float(arr.min()), max_R2=float(arr.max()),
                per_flock_R2=json.dumps([round(float(x), 6) for x in vals]),
                per_flock_lam=json.dumps(lam_res[m]),
            )
            for lab, rv, lv in zip(labs, vals, lam_res[m]):
                row[f"R2_flock{lab}"] = float(rv)
                row[f"lam_flock{lab}"] = float(lv)
            abs_rows.append(row)
    df_abs = pd.DataFrame(abs_rows)
    df_abs.to_csv(os.path.join(RERUN_DIR, "diag_densejoint_abs_r2.csv"), index=False)

    # Per-flock diagnostic summary across ALL 6 deposited jackdaw labels (01..06)
    qr = pd.read_csv(os.path.join(RES_DIR, "jackdaw_quadratic_residual.csv")).set_index("file")
    na = pd.read_csv(os.path.join(RES_DIR, "noise_audit.csv"))
    na = na[na.dataset == "jackdaw"].set_index("file")
    sc_main = pd.read_csv(os.path.join(RES_DIR, "scores_jackdaw_main_multi.csv"), keep_default_na=False, na_values=[""])
    sc_j02 = pd.read_csv(os.path.join(RES_DIR, "scores_jackdaw_j02_multi.csv"), keep_default_na=False, na_values=[""])

    diag_rows = []
    for lab in ["01", "02", "03", "04", "05", "06"]:
        fname = f"DataS1_flock{lab}.npz"
        flabel = f"DataS1_flock{lab}"
        fn = os.path.join(TRACKS_DIR, "jackdaw", fname)
        z = np.load(fn, allow_pickle=True)
        P = z["P"].astype(float); dt = float(z["dt"])
        T, N = P.shape[:2]
        K = p2.kinematics2(P, dt, 0.15)
        pos, s, psi, om = K["pos"], K["s"], K["psi"], K["omega"]
        fin_pos = np.isfinite(P[..., 0])
        n_sim = fin_pos.sum(1)
        n_sim_pos = n_sim[n_sim > 0]
        vz = np.gradient(P[..., 2], dt, axis=0)
        z_spread = np.array([np.nanstd(P[f, :, 2]) if fin_pos[f].sum() >= 3 else np.nan for f in range(T)])
        s_med = float(np.nanmedian(s))
        okk = np.isfinite(psi) & np.isfinite(s) & (s > 0.25 * s_med)
        ux = np.where(okk, np.cos(psi), 0.0); uy = np.where(okk, np.sin(psi), 0.0)
        cnt = okk.sum(1)
        pol = np.where(cnt >= 3, np.hypot(ux.sum(1), uy.sum(1)) / np.maximum(cnt, 1), np.nan)
        _, nn = build2.nnd_series(P[..., :2])
        gt = p2.group_turn(K)
        if lab == "02":
            sub = sc_j02[(sc_j02.exp == "main") & (sc_j02.W == 0.4) & (sc_j02.resp == "turn") & (sc_j02.fold == 1)].set_index("model")
        else:
            sub = sc_main[(sc_main.exp == "main") & (sc_main.W == 0.4) & (sc_main.resp == "turn") & (sc_main.fold_label == flabel)].set_index("model")
        # Also compute median s/r and fraction of extreme distances/speeds
        r_B = float(sub.loc["B", "R2"]); r_S = float(sub.loc["S", "R2"])
        r_SV = float(sub.loc["SV", "R2"]); r_SVO = float(sub.loc["SVO", "R2"])
        row = dict(
            flock=f"Flock {lab}",
            in_main=(lab != "02"),
            duration_s=round(T * dt, 1),
            n_fragments=int(N),
            med_simultaneous_birds=float(np.median(n_sim_pos)),
            max_simultaneous_birds=int(n_sim.max()),
            med_speed_ms=round(s_med, 2),
            iqr_speed_ms=round(float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25)), 2),
            med_nnd_m=round(float(np.nanmedian(nn)), 2),
            med_polarization=round(float(np.nanmedian(pol)), 4),
            med_abs_omega_rads=round(float(np.nanmedian(np.abs(om[okk]))), 3),
            p95_abs_omega_rads=round(float(np.nanpercentile(np.abs(om[okk]), 95)), 3),
            med_group_turn_rads=round(float(np.nanmedian(np.abs(gt[np.isfinite(gt)]))), 3),
            p90_group_turn_rads=round(float(np.nanpercentile(np.abs(gt[np.isfinite(gt)]), 90)), 3),
            med_abs_vz_ms=round(float(np.nanmedian(np.abs(vz[okk & np.isfinite(vz)]))), 2),
            med_z_sd_m=round(float(np.nanmedian(z_spread)), 2),
            quad_rms_mm=round(float(qr.loc[fname, "rms_mm"]), 2),
            sigma_nnd_pct=round(float(na.loc[fname, "sigma_over_nnd"] * 100), 2),
            rows_main=int(sub.loc["SVO", "n_test"]),
            R2_B=round(r_B, 4),
            R2_S=round(r_S, 4),
            R2_SV=round(r_SV, 4),
            R2_SVO=round(r_SVO, 4),
            SV_minus_B=round(r_SV - r_B, 4),
            SVO_minus_SV=round(r_SVO - r_SV, 4),
            lam_SV=float(sub.loc["SV", "lam"]),
            lam_SVO=float(sub.loc["SVO", "lam"]),
        )
        diag_rows.append(row)
        print(f"  {row['flock']}: dur={row['duration_s']}s, frags={row['n_fragments']}, medN={row['med_simultaneous_birds']:.0f}, "
              f"s={row['med_speed_ms']}m/s, NND={row['med_nnd_m']}m, pol={row['med_polarization']:.3f}, "
              f"|w|={row['med_abs_omega_rads']}(p95={row['p95_abs_omega_rads']}), |vz|={row['med_abs_vz_ms']}, "
              f"zSD={row['med_z_sd_m']}m, rms={row['quad_rms_mm']}mm, "
              f"B={row['R2_B']:.4f}, S={row['R2_S']:.4f}, SV={row['R2_SV']:.4f}, SVO={row['R2_SVO']:.4f}, "
              f"SV-B={row['SV_minus_B']:+.4f}, SVO-SV={row['SVO_minus_SV']:+.4f}, lamSV={row['lam_SV']}")

    # Extra quick probe on Flock 04 SV-B=-0.1535: check what feature distribution in Flock 04 differs (e.g. d_ref/r, s_j/s_ref, |y_turn| variance)
    R_main, _ = build2.build("jackdaw", TRACKS_DIR, "main")
    print("\n  Flock-by-flock SV predictor & target scale check (main rows, W=0.4 s):")
    y_all = R_main["y_turn"][:, 1].astype(float)
    for fi, lab in enumerate(["01", "03", "04", "05", "06"]):
        m = (R_main["trial"] == fi) & np.isfinite(y_all)
        inv = (R_main["d_ref"][m, None] / R_main["r"][m, :3])
        sh = (R_main["sj"][m, :3] / R_main["s_ref"][m, None])
        th = R_main["th"][m, :3]; ph = R_main["ph"][m, :3]
        print(f"    Flock {lab}: n={m.sum():5d}, y_sd={np.nanstd(y_all[m]):.3f}, y_p95={np.nanpercentile(np.abs(y_all[m]),95):.3f}, "
              f"d_ref={np.median(R_main['d_ref'][m]):.2f}, s_ref={np.median(R_main['s_ref'][m]):.2f}, "
              f"p95(d_ref/r)={np.nanpercentile(inv,95):.2f}, p99(d_ref/r)={np.nanpercentile(inv,99):.2f}, "
              f"sd(sin_ph)={np.nanstd(np.sin(ph)):.3f}, sd(inv*sh*sin_ph)={np.nanstd(inv*sh*np.sin(ph)):.3f}")

    pd.DataFrame(diag_rows).to_csv(os.path.join(RERUN_DIR, "diag_jackdaw_flock_summary.csv"), index=False)
    return best_lag9


def run_sim_dense_calibration(dense9_max_lag):
    print("\n" + "=" * 72)
    print(f"SIMULATED GENERATORS SYMMETRIC DenseH9 (1..{dense9_max_lag}) / DenseH24 / DenseH24+BG (grid obs, W=0.4 s)")
    print("=" * 72)
    obs = json.load(open(os.path.join(CODE_DIR, "obs_models.json")))["grid"]
    cal = pd.read_csv(os.path.join(RES_DIR, "calibration_folds.csv"))

    out_rows = []
    for gen in calib2.GENS:
        t0 = time.time()
        parts = []
        for ti, seed in enumerate(calib2.SEEDS):
            P, dt = calib2.clean(SIM_CACHE, gen, seed)
            K0 = p2.kinematics2(P, dt, calib2.WIN_S)
            sw = float(np.nanmedian(K0["s"]) * K0["win"] * dt)
            rng = np.random.default_rng(1000 + seed)
            Q = sim2.observe(P, obs["model"], obs.get("sigma_sw", 0.0) * sw, rng,
                             step=obs.get("step_sw", 0.0) * sw if obs.get("step_sw") else None,
                             corr_frames=obs.get("corr_frames", 0.0))
            d = build_dense_from_P(Q, dt, sample_s=0.2, win_s=calib2.WIN_S, vmin_frac=0.25, W_s=0.4, dense9_max_lag=dense9_max_lag)
            d["trial"] = np.full(len(d["y"]), ti, dtype=np.int32)
            parts.append(d)

        r2_res, lam_res, n_test_list, n_rows, p_dims = eval_dense_models(parts, [str(s) for s in calib2.SEEDS])
        # Sanity check against archived calibration_folds.csv
        cg = cal[(cal.gen == gen) & (cal.obs == "grid") & (cal.W == 0.4)]
        cp = cg.pivot_table(index="fold", columns="model", values="R2")
        cal_svo_sv = float((cp["SVO"] - cp["SV"]).mean())
        cal_sho_sh = float((cp["SHO"] - cp["SH"]).mean())

        contrasts = [
            ("SVO", "SV"),
            ("SparseH+Near", "SparseH"),
            ("SparseH+BG0+Near", "SparseH+BG0"),
            ("DenseH9+Near", "DenseH9"),
            ("DenseH24+Near", "DenseH24"),
            ("DenseH24+Far", "DenseH24"),
            ("DenseH24+BG+Near", "DenseH24+BG"),
            ("DenseH24+BG+Far", "DenseH24+BG"),
        ]
        print(f"\n  [{gen}] rows={n_rows:,} ({time.time()-t0:.1f}s)  [calib ref: SVO-SV={cal_svo_sv:.4f}, SHO-SH={cal_sho_sh:.4f}]")
        print("    Abs R2:", {m: round(float(np.mean(r2_res[m])), 4) for m in ["B", "SV", "SVO", "SparseH", "DenseH9", "DenseH24", "DenseH24+BG", "DenseH24+BG+Near"]})
        for a, b in contrasts:
            d = np.array(r2_res[a]) - np.array(r2_res[b])
            sem = float(d.std(ddof=1) / np.sqrt(len(d)))
            pval = float(summ.signflip_p(d))
            print(f"    {a:18s} - {b:14s}: {d.mean():+.4f} +- {sem:.4f} ({int((d>0).sum())}/{len(d)}, P={pval:.4f})  R2_b={np.mean(r2_res[b]):.4f} -> R2_a={np.mean(r2_res[a]):.4f}")
            out_rows.append(dict(
                gen=gen, obs="grid", W=0.4, rows=n_rows, folds=len(d),
                contrast=f"{a}-{b}", model_a=a, model_b=b,
                mean=float(d.mean()), sem=sem, n_pos=int((d > 0).sum()), n=len(d),
                p_signflip=pval, min=float(d.min()), max=float(d.max()),
                R2_a_mean=float(np.mean(r2_res[a])), R2_b_mean=float(np.mean(r2_res[b])),
                per_fold=json.dumps([round(float(x), 6) for x in d]),
            ))
    pd.DataFrame(out_rows).to_csv(os.path.join(RERUN_DIR, "diag_sim_dense_results.csv"), index=False)


def run_pedestrian_scaling():
    print("\n" + "=" * 72)
    print("PEDESTRIAN SCALING: PEDESTRIAN DIMENSIONALLY CONSISTENT EQ. (1) SCALING CHECK (9 runs)")
    print("=" * 72)
    t0 = time.time()
    R, meta = build2.build("human", TRACKS_DIR, "main")
    folds = p2.folds_by(R["trial"], n_max=10)
    print(f"  Built human main rows={len(R['frame']):,}, runs={len(meta)} in {time.time()-t0:.1f}s")
    for m in meta:
        print(f"    {m['file']}: d_ref={m['d_ref']:.3f} m, s_ref={m['s_ref']:.3f} m/s, tau=d_ref/s_ref={m['d_ref']/m['s_ref']:.3f} s, rows={m['rows']}")

    # Variant 1: standard (exact reproduction of main pipeline)
    # Variant 2: dimensionless OF (multiply los and E by tau_run = d_ref / s_ref so Eq. 1 holds across runs in dimensionless units)
    R_dimless = dict(R)
    tau_run = (R["d_ref"] / R["s_ref"])[:, None].astype(R["los"].dtype)
    R_dimless["los"] = R["los"] * tau_run
    R_dimless["E"] = R["E"] * tau_run

    # Variant 3: physical SV (set d_ref=1.0, s_ref=1.0 inside SV's velocity terms ONLY, keeping g=ln(r/d_ref) and B's si unchanged?
    # Simpler & cleanest: scale SV's 3 velocity terms by s_ref / d_ref, leaving B and S0 identical to standard!)
    # We'll score using custom design for Variant 3, and exact p2.score for Variants 1 & 2.
    models = {"B": ["B"], "S": ["B", "S0"], "SV": ["B", "SV"], "SVF": ["B", "SV", "OF"],
              "SVO": ["B", "SV", "OM"], "SVFO": ["B", "SV", "OF", "OM"], "C": ["B", "OF", "OM"], "BO": ["B", "OM"]}
    rank_models = {"B": ["B"], "SV_near": ["B", "SV@0-2"], "SVO_near": ["B", "SV@0-2", "OM@0-2"],
                   "SV_mid": ["B", "SV@9-11"], "SVO_mid": ["B", "SV@9-11", "OM@9-11"],
                   "SV_far": ["B", "SV@19-21"], "SVO_far": ["B", "SV@19-21", "OM@19-21"]}

    out_rows = []
    for variant, R_use in [("standard", R), ("dimless_OF", R_dimless)]:
        for li, W in enumerate([0.2, 0.4, 0.8, 1.6]):
            sc, pooled, nfin = p2.score(R_use, folds, "turn", li, models, W)
            print(f"\n  [{variant}] W={W} s (rows={nfin:,}):")
            for a, b in [("SVF", "SV"), ("SVO", "SV"), ("SVFO", "SVF"), ("C", "S"), ("SV", "B"), ("BO", "B")]:
                d = np.array([r[f"R2_{a}"] - r[f"R2_{b}"] for r in sc if f"R2_{a}" in r and f"R2_{b}" in r])
                sem = float(d.std(ddof=1) / np.sqrt(len(d)))
                pval = float(summ.signflip_p(d))
                r2a = float(np.mean([r[f"R2_{a}"] for r in sc if f"R2_{a}" in r]))
                r2b = float(np.mean([r[f"R2_{b}"] for r in sc if f"R2_{b}" in r]))
                pa = float(p2.pooled_r2(pooled, a)); pb = float(p2.pooled_r2(pooled, b))
                print(f"    {a:4s}-{b:3s}: mean={d.mean():+.4f} +- {sem:.4f} ({int((d>0).sum())}/{len(d)}, P={pval:.4f}) "
                      f"range=[{d.min():+.4f}, {d.max():+.4f}]  R2({b})={r2b:.4f}, R2({a})={r2a:.4f}, pooled_diff={pa-pb:+.4f}")
                out_rows.append(dict(
                    variant=variant, W=W, rows=nfin, contrast=f"{a}-{b}",
                    mean=float(d.mean()), sem=sem, n_pos=int((d > 0).sum()), n=len(d),
                    p_signflip=pval, min=float(d.min()), max=float(d.max()),
                    R2_a_mean=r2a, R2_b_mean=r2b, pooled_a=pa, pooled_b=pb,
                    per_fold=json.dumps([round(float(x), 6) for x in d]),
                ))

    # Also test Variant 3 (physical SV: multiply SV's 3 velocity terms by s_ref/d_ref so SV and original OF are both in s^-1)
    print("\n  [phys_SV (SV velocity terms in s^-1, original OF in s^-1)]")
    for li, W in enumerate([0.2, 0.4, 0.8, 1.6]):
        y = R["y_turn"][:, li].astype(float)
        XB, pB = p2.design(R, ["B"], "turn", W)
        XS0, pS0 = p2.design(R, ["S0"], "turn", W)
        XSV, pSV = p2.design(R, ["SV"], "turn", W)
        # In block SV (turn), cols 0..8 are S0 (3*3), cols 9..17 are velocity terms (3*3)
        XSV_phys = XSV.copy()
        inv_tau = (R["s_ref"] / R["d_ref"])[:, None]
        XSV_phys[:, 9:] *= inv_tau
        XOF, pOF = p2.design(R, ["OF"], "turn", W)
        XOM, pOM = p2.design(R, ["OM"], "turn", W)
        Xs = {
            "B": (XB, pB),
            "S": (np.c_[XB, XS0], np.r_[pB, pS0]),
            "SV": (np.c_[XB, XSV_phys], np.r_[pB, pSV]),
            "SVF": (np.c_[XB, XSV_phys, XOF], np.r_[pB, pSV, pOF]),
            "SVO": (np.c_[XB, XSV_phys, XOM], np.r_[pB, pSV, pOM]),
            "SVFO": (np.c_[XB, XSV_phys, XOF, XOM], np.r_[pB, pSV, pOF, pOM]),
            "C": (np.c_[XB, XOF, XOM], np.r_[pB, pOF, pOM]),
        }
        fin = np.isfinite(y)
        for X, _ in Xs.values():
            fin &= np.isfinite(X).all(1)
        res = {m: [] for m in Xs}; pooled = {m: [] for m in Xs}; pooled["y"] = []
        for fi, te in enumerate(folds):
            tr = ~te & fin; tt = te & fin
            ytr, yte = p2.winsor_y(y[tr], y[tt], True)
            pooled["y"].append(yte)
            for m, (X, par) in Xs.items():
                fit = p2.fit_ridge(X[tr], ytr, par, groups=R["trial"][tr])
                yh = p2.predict(fit, X[tt])
                res[m].append(float(p2.r2(yte, yh)))
                pooled[m].append(yh)
        print(f"\n  [phys_SV] W={W} s (rows={int(fin.sum()):,}):")
        for a, b in [("SVF", "SV"), ("SVO", "SV"), ("SVFO", "SVF"), ("C", "S"), ("SV", "B")]:
            d = np.array(res[a]) - np.array(res[b])
            sem = float(d.std(ddof=1) / np.sqrt(len(d)))
            pval = float(summ.signflip_p(d))
            r2a = float(np.mean(res[a])); r2b = float(np.mean(res[b]))
            pa = float(p2.pooled_r2(pooled, a)); pb = float(p2.pooled_r2(pooled, b))
            print(f"    {a:4s}-{b:3s}: mean={d.mean():+.4f} +- {sem:.4f} ({int((d>0).sum())}/{len(d)}, P={pval:.4f}) "
                  f"range=[{d.min():+.4f}, {d.max():+.4f}]  R2({b})={r2b:.4f}, R2({a})={r2a:.4f}, pooled_diff={pa-pb:+.4f}")
            out_rows.append(dict(
                variant="phys_SV", W=W, rows=int(fin.sum()), contrast=f"{a}-{b}",
                mean=float(d.mean()), sem=sem, n_pos=int((d > 0).sum()), n=len(d),
                p_signflip=pval, min=float(d.min()), max=float(d.max()),
                R2_a_mean=r2a, R2_b_mean=r2b, pooled_a=pa, pooled_b=pb,
                per_fold=json.dumps([round(float(x), 6) for x in d]),
            ))

    # Also verify rank flatness under phys_SV at W=0.4 s
    y = R["y_turn"][:, 1].astype(float)
    XB, pB = p2.design(R, ["B"], "turn", 0.4)
    inv_tau = (R["s_ref"] / R["d_ref"])[:, None]
    Xs_rk = {}
    for nm, rg in [("near", "0-2"), ("mid", "9-11"), ("far", "19-21")]:
        XSV, pSV = p2.design(R, [f"SV@{rg}"], "turn", 0.4)
        XSV[:, 9:] *= inv_tau
        XOM, pOM = p2.design(R, [f"OM@{rg}"], "turn", 0.4)
        Xs_rk[f"SV_{nm}"] = (np.c_[XB, XSV], np.r_[pB, pSV])
        Xs_rk[f"SVO_{nm}"] = (np.c_[XB, XSV, XOM], np.r_[pB, pSV, pOM])
    fin = np.isfinite(y)
    for X, _ in Xs_rk.values():
        fin &= np.isfinite(X).all(1)
    rk_res = {m: [] for m in Xs_rk}
    for fi, te in enumerate(folds):
        tr = ~te & fin; tt = te & fin
        if tt.sum() < 50: continue
        ytr, yte = p2.winsor_y(y[tr], y[tt], True)
        for m, (X, par) in Xs_rk.items():
            fit = p2.fit_ridge(X[tr], ytr, par, groups=R["trial"][tr])
            rk_res[m].append(float(p2.r2(yte, p2.predict(fit, X[tt]))))
    print(f"\n  [phys_SV ranks at W=0.4 s, rows={int(fin.sum()):,}, runs={len(rk_res['SV_near'])}]:")
    for nm in ["near", "mid", "far"]:
        d = np.array(rk_res[f"SVO_{nm}"]) - np.array(rk_res[f"SV_{nm}"])
        print(f"    SVO_{nm} - SV_{nm}: {d.mean():+.4f} +- {d.std(ddof=1)/np.sqrt(len(d)):.4f} ({int((d>0).sum())}/{len(d)})")
        out_rows.append(dict(
            variant="phys_SV_ranks", W=0.4, rows=int(fin.sum()), contrast=f"SVO_{nm}-SV_{nm}",
            mean=float(d.mean()), sem=float(d.std(ddof=1)/np.sqrt(len(d))), n_pos=int((d > 0).sum()), n=len(d),
            p_signflip=float(summ.signflip_p(d)), min=float(d.min()), max=float(d.max()),
            R2_a_mean=float(np.mean(rk_res[f"SVO_{nm}"])), R2_b_mean=float(np.mean(rk_res[f"SV_{nm}"])),
            pooled_a=np.nan, pooled_b=np.nan,
            per_fold=json.dumps([round(float(x), 6) for x in d]),
        ))

    pd.DataFrame(out_rows).to_csv(os.path.join(RERUN_DIR, "diag_human_eq1_scale.csv"), index=False)


if __name__ == "__main__":
    t_all = time.time()
    lag9 = run_jackdaw_diagnostics()
    run_sim_dense_calibration(lag9)
    run_pedestrian_scaling()
    print(f"\nALL DIAGNOSTIC CHECKS DONE in {time.time() - t_all:.1f}s")
