
"""
pipeline.py -- state-versus-change analysis of collective-motion trajectories.

All quantities used as predictors at time t are computed from data at or before t
(causal Savitzky-Golay filtering), so the model forecasts the focal individual's
future motion from information available now.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def odd_int(x):
    x = int(round(x));  return x if x % 2 == 1 else x + 1

def causal_sg(x, win, order, deriv, dt):
    """Causal Savitzky-Golay estimate (polynomial fitted to the last `win` samples,
    evaluated at the last one) along axis 0. NaN where any sample in the window is NaN."""
    c = savgol_coeffs(win, order, deriv=deriv, delta=dt, pos=win - 1, use="dot")
    out = np.full(x.shape, np.nan)
    if x.shape[0] < win:
        return out
    if x.size * win * 8 <= 2e9:
        sw = sliding_window_view(x, win, axis=0)
        out[win - 1:] = np.tensordot(sw, c, axes=([-1], [0]))
    else:                                   # same sum, without materialising the windows (long filters)
        n = x.shape[0] - win + 1
        acc = np.zeros((n,) + x.shape[1:])
        for k in range(win):
            acc += c[k] * x[k:k + n]
        out[win - 1:] = acc
    return out

def centred_sg(x, win, order, deriv, dt):
    """Centred Savitzky-Golay estimate along axis 0 (NaN near ends and gaps)."""
    h = win // 2
    c = savgol_coeffs(win, order, deriv=deriv, delta=dt, pos=h, use="dot")
    out = np.full(x.shape, np.nan)
    if x.shape[0] < win:
        return out
    if x.size * win * 8 <= 2e9:
        sw = sliding_window_view(x, win, axis=0)
        out[h:x.shape[0] - h] = np.tensordot(sw, c, axes=([-1], [0]))
    else:                                   # same sum, without materialising the windows (long filters)
        n = x.shape[0] - win + 1
        acc = np.zeros((n,) + x.shape[1:])
        for k in range(win):
            acc += c[k] * x[k:k + n]
        out[h:h + n] = acc
    return out

def kinematics(P, dt, win_s, order=2):
    """P: (T, N, 3) positions (z = 0 for planar data). Returns causal kinematics."""
    win = max(odd_int(win_s / dt), order + 2 if (order + 2) % 2 == 1 else order + 3)
    pos = causal_sg(P, win, order, 0, dt)
    vel = causal_sg(P[..., :2], win, order, 1, dt)
    acc = causal_sg(P[..., :2], win, order, 2, dt)
    vx, vy, ax, ay = vel[..., 0], vel[..., 1], acc[..., 0], acc[..., 1]
    s = np.hypot(vx, vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        omega = (vx * ay - vy * ax) / s ** 2
        at = (vx * ax + vy * ay) / s
    vel_c = centred_sg(P[..., :2], win, order, 1, dt); acc_c = centred_sg(P[..., :2], win, order, 2, dt)
    cvx, cvy, cax, cay = vel_c[..., 0], vel_c[..., 1], acc_c[..., 0], acc_c[..., 1]
    sc = np.hypot(cvx, cvy)
    with np.errstate(invalid="ignore", divide="ignore"):
        omega_c = (cvx * cay - cvy * cax) / sc ** 2
        at_c = (cvx * cax + cvy * cay) / sc
    return dict(pos=pos, s=s, psi=np.arctan2(vy, vx), omega=omega, at=at, dt=dt, win=win,
                omega_c=omega_c, at_c=at_c, s_c=sc, raw=P[..., :2])

# ---------------------------------------------------------------- arena walls
def walls_ring(cx, cy, r_in, r_out):
    def f(xy, psi):
        dx, dy = xy[..., 0] - cx, xy[..., 1] - cy
        r = np.hypot(dx, dy); ang = np.arctan2(dy, dx)
        return [(wrap(ang - psi), r_out - r), (wrap(ang + np.pi - psi), r - r_in)]
    return f

def walls_box(x0, x1, y0, y1, use_x=True, use_y=True):
    def f(xy, psi):
        out = []
        if use_y:
            out += [(wrap(np.pi / 2 - psi), y1 - xy[..., 1]), (wrap(-np.pi / 2 - psi), xy[..., 1] - y0)]
        if use_x:
            out += [(wrap(0.0 - psi), x1 - xy[..., 0]), (wrap(np.pi - psi), xy[..., 0] - x0)]
        return out
    return f

def walls_circle(cx, cy, R):
    def f(xy, psi):
        dx, dy = xy[..., 0] - cx, xy[..., 1] - cy
        return [(wrap(np.arctan2(dy, dx) - psi), R - np.hypot(dx, dy))]
    return f

# ---------------------------------------------------------------- features
def build_rows(K, frames, k, taus, lags, vmin, walls=None, ell=1.0, shift=0, d_ref=1.0, chunk=400, rank_offset=0):
    """Rows of predictors and responses for one trial.
    K: kinematics dict; frames: candidate focal frames; taus, lags: in frames.
    shift: neighbours' data taken `shift` frames later (circularly) -- the time-shuffle null.
    Returns dict of arrays (one row per focal individual x frame)."""
    pos, s, psi, om, at = K["pos"], K["s"], K["psi"], K["omega"], K["at"]
    T, N = s.shape
    dt = K["dt"]; tmax = max(taus); lmax = max(max(lags), 5) + 1
    frames = np.asarray([f for f in frames if f - tmax >= 0 and f + lmax < T])
    okk = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(s) & (s > vmin)
    out = {key: [] for key in ["frame", "focal", "base", "S", "C", "Sh", "y_turn", "y_speed", "nnd", "raw", "hist"]}
    c0 = 0
    while c0 < len(frames):
        fr = frames[c0:c0 + chunk]
        frn = (fr + shift) % T
        foc_ok_full = okk[fr]
        nb_ok_full = okk[frn].copy()
        for tau in taus:
            nb_ok_full &= okk[(frn - tau) % T] if shift else okk[fr - tau]
        act = np.nonzero(foc_ok_full.any(0) | nb_ok_full.any(0))[0]       # individuals present in this chunk
        Na = len(act)
        if len(fr) > 1 and len(fr) * Na * Na > 2.5e7:                    # shrink chunk for big groups
            chunk = max(1, int(2.5e7 // max(1, Na * Na))); continue
        c0 += len(fr)
        if Na < k + rank_offset + 1:
            continue
        foc_ok = foc_ok_full[:, act]; nb_ok = nb_ok_full[:, act]
        Pi = pos[fr][:, act]; Pj = pos[frn][:, act]
        D = np.linalg.norm(Pi[:, :, None, :] - Pj[:, None, :, :], axis=-1)   # (c,Na,Na)
        D = np.where(nb_ok[:, None, :] & (D > 0.02 * d_ref), D, np.inf)
        D[:, np.arange(Na), np.arange(Na)] = np.inf
        kk = k + rank_offset
        idx = np.argpartition(D, kk - 1, axis=-1)[..., :kk] if Na > kk else np.argsort(D, -1)[..., :kk]
        dsel = np.take_along_axis(D, idx, -1)
        order_ = np.argsort(dsel, -1); idx = np.take_along_axis(idx, order_, -1); dsel = np.take_along_axis(dsel, order_, -1)
        idx = idx[..., rank_offset:]; dsel = dsel[..., rank_offset:]          # neighbours ranked rank_offset+1 .. rank_offset+k
        good = foc_ok & np.isfinite(dsel).all(-1)            # (c,N)
        ci, ia = np.nonzero(good)
        if len(ci) == 0:
            continue
        ii = act[ia]; jj = act[idx[ci, ia]]                  # back to full individual indices; jj (n,k)
        f0 = fr[ci]; fj = frn[ci]
        # focal quantities
        psi_i = psi[f0, ii]; xi = pos[f0, ii]
        # neighbour quantities at t
        xj = pos[fj[:, None], jj]; psij = psi[fj[:, None], jj]
        dvec = xj - xi[:, None, :]
        d = np.linalg.norm(dvec, axis=-1)
        alpha = np.arctan2(dvec[..., 1], dvec[..., 0])
        th = wrap(alpha - psi_i[:, None]); ph = wrap(psij - psi_i[:, None])
        g = np.log(d / d_ref)
        S_turn = np.concatenate([np.sin(th), np.sin(ph), np.sin(th) * g], 1)
        S_speed = np.concatenate([np.cos(th), np.cos(ph), np.cos(th) * g], 1)
        Cs, Shs, raw_t = {}, {}, {}
        for tau in taus:
            f0t = f0 - tau; fjt = (fj - tau) % T if shift else fj - tau
            xi_t = pos[f0t, ii]; psi_i_t = psi[f0t, ii]
            xj_t = pos[fjt[:, None], jj]; psij_t = psi[fjt[:, None], jj]
            dvec_t = xj_t - xi_t[:, None, :]
            d_t = np.linalg.norm(dvec_t, axis=-1); alpha_t = np.arctan2(dvec_t[..., 1], dvec_t[..., 0])
            los = wrap(alpha - alpha_t) / (tau * dt)              # line-of-sight rotation rate (allocentric)
            E = -(d - d_t) / (tau * dt * d)                        # relative expansion rate (looming)
            Om = wrap(psij - psij_t) / (tau * dt)                  # neighbour's own turning rate
            raw_t[tau] = (los, E, Om)
            Cs[tau] = (np.concatenate([np.cos(th) * los, Om, np.sin(th) * E], 1),
                       np.concatenate([np.sin(th) * los, np.sin(th) * Om, np.cos(th) * E], 1))
            th_t = wrap(alpha_t - psi_i_t[:, None]); ph_t = wrap(psij_t - psi_i_t[:, None]); g_t = np.log(d_t / d_ref)
            Shs[tau] = (np.concatenate([np.sin(th_t), np.sin(ph_t), np.sin(th_t) * g_t], 1),
                        np.concatenate([np.cos(th_t), np.cos(ph_t), np.cos(th_t) * g_t], 1))
        # instantaneous change features from the same causal filter as the state features
        vi = s[f0, ii][:, None, None] * np.stack([np.cos(psi_i), np.sin(psi_i)], -1)[:, None, :]
        sj = s[fj[:, None], jj]
        vj = sj[..., None] * np.stack([np.cos(psij), np.sin(psij)], -1)
        dvv = vj - vi; rr = dvec[..., :2]; dh2 = np.sum(rr ** 2, -1)
        los0 = (rr[..., 0] * dvv[..., 1] - rr[..., 1] * dvv[..., 0]) / dh2
        E0 = -(rr[..., 0] * dvv[..., 0] + rr[..., 1] * dvv[..., 1]) / dh2
        Om0 = om[fj[:, None], jj]
        raw_t["inst"] = (los0, E0, Om0)
        Cs["inst"] = (np.concatenate([np.cos(th) * los0, Om0, np.sin(th) * E0], 1),
                      np.concatenate([np.sin(th) * los0, np.sin(th) * Om0, np.cos(th) * E0], 1))
        Shs["inst"] = Shs[taus[0]]
        # baseline: own motion now + walls
        bt = [om[f0, ii]]; bs = [s[f0, ii], at[f0, ii]]
        if walls is not None:
            for thw, dw in walls(xi[:, :2], psi_i):
                ew = np.exp(-np.clip(dw, 0, None) / ell)
                bt += [np.sin(thw) * ew, np.sin(thw)]
                bs += [np.cos(thw) * ew, ew]
        base_turn = np.stack(bt, 1); base_speed = np.stack(bs, 1)
        hist_turn = np.stack([om[f0 - tau, ii] for tau in taus], 1)
        hist_speed = np.stack([s[f0 - tau, ii] for tau in taus] + [at[f0 - tau, ii] for tau in taus], 1)
        # responses
        yt, ys = [], []
        for L in lags:
            # response: turning rate and tangential acceleration of a quadratic fitted to the focal's
            # raw positions in the future window (t, t+L] -- no sample shared with the predictors
            W = max(L, 5)
            c1 = savgol_coeffs(W, 2, deriv=1, delta=dt, pos=W // 2, use="dot")
            c2 = savgol_coeffs(W, 2, deriv=2, delta=dt, pos=W // 2, use="dot")
            fut = K["raw"][f0[:, None] + 1 + np.arange(W)[None, :], ii[:, None]]      # (n, W, 2)
            vf = np.einsum("nwd,w->nd", fut, c1); af = np.einsum("nwd,w->nd", fut, c2)
            sf = np.hypot(vf[:, 0], vf[:, 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                omf = (vf[:, 0] * af[:, 1] - vf[:, 1] * af[:, 0]) / sf ** 2
                atf = (vf[:, 0] * af[:, 0] + vf[:, 1] * af[:, 1]) / sf
            okf = np.isfinite(omf) & (sf > vmin)
            yt.append(np.where(okf, omf, np.nan)); ys.append(np.where(okf, atf, np.nan))
        out["frame"].append(f0); out["focal"].append(ii)
        out["base"].append((base_turn, base_speed)); out["S"].append((S_turn, S_speed)); out["hist"].append((hist_turn, hist_speed))
        out["C"].append(Cs); out["Sh"].append(Shs)
        out["raw"].append(dict(d=d, th=th, ph=ph, s_i=s[f0, ii], s_j=s[fj[:, None], jj], **{f"{nm}_{tau}": raw_t[tau][q] for tau in list(taus) + ["inst"] for q, nm in enumerate(["los", "E", "Om"])}))
        out["y_turn"].append(np.stack(yt, 1)); out["y_speed"].append(np.stack(ys, 1)); out["nnd"].append(d[:, 0])
    if not out["frame"]:
        return None
    R = dict(frame=np.concatenate(out["frame"]), focal=np.concatenate(out["focal"]),
             nnd=np.concatenate(out["nnd"]),
             y_turn=np.concatenate(out["y_turn"]), y_speed=np.concatenate(out["y_speed"]))
    for key in out["raw"][0]:
        R["raw_" + key] = np.concatenate([r_[key] for r_ in out["raw"]])
    for p, name in [(0, "turn"), (1, "speed")]:
        R["B_" + name] = np.concatenate([b[p] for b in out["base"]])
        R["H_" + name] = np.concatenate([b[p] for b in out["hist"]])
        R["S_" + name] = np.concatenate([b[p] for b in out["S"]])
        for tau in list(taus) + ["inst"]:
            R[f"C_{name}_{tau}"] = np.concatenate([c[tau][p] for c in out["C"]])
            R[f"Sh_{name}_{tau}"] = np.concatenate([c[tau][p] for c in out["Sh"]])
    return R

def concat_rows(rows_list, group_ids):
    keys = rows_list[0].keys()
    R = {k: np.concatenate([r[k] for r in rows_list]) for k in keys}
    R["group"] = np.concatenate([np.full(len(r["frame"]), g) for r, g in zip(rows_list, group_ids)])
    return R

# ---------------------------------------------------------------- models
def _fit_predict(Xtr, ytr, Xte, lam=1e-3):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    A1 = np.c_[np.ones(len(A)), A]; B1 = np.c_[np.ones(len(B)), B]
    reg = lam * len(A) * np.eye(A1.shape[1]); reg[0, 0] = 0
    w = np.linalg.solve(A1.T @ A1 + reg, A1.T @ ytr)
    return B1 @ w

def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

def winsor(ytr, yte, q=0.005):
    lo, hi = np.quantile(ytr, [q, 1 - q])
    return np.clip(ytr, lo, hi), np.clip(yte, lo, hi)

def design(R, resp, tau, which):
    blocks = [R["B_" + resp]]
    if "+" in which: blocks.append(R["H_" + resp])
    if "S" in which: blocks.append(R["S_" + resp])
    if "C" in which: blocks.append(R[f"C_{resp}_{tau}"] if not isinstance(tau, (int, np.integer)) else R[f"C_{resp}_q{tau}"])
    if "H" in which: blocks.append(R[f"Sh_{resp}_{tau}"] if not isinstance(tau, (int, np.integer)) else R[f"Sh_{resp}_q{tau}"])
    return np.concatenate(blocks, 1)

MODELS = {"B": "", "S": "S", "C": "C", "SC": "SC", "SH": "SH", "B+": "+", "S+": "S+", "C+": "C+", "SC+": "SC+"}

def score_split(R, tr, te, resp, li, tau, models=("B", "S", "C", "SC", "SH"), mask_te=None, mask_tr=None):
    y = R["y_" + resp][:, li]
    ok_tr = tr & np.isfinite(y); ok_te = te & np.isfinite(y)
    if mask_te is not None: ok_te &= mask_te
    if mask_tr is not None: ok_tr &= mask_tr
    fin = np.ones(len(y), bool)                     # identical rows for every model: drop rows with any non-finite feature
    for m in models:
        fin &= np.isfinite(design(R, resp, tau, MODELS[m])).all(1)
    ok_tr &= fin; ok_te &= fin
    ytr, yte = winsor(y[ok_tr], y[ok_te])
    out = {}
    for m in models:
        X = design(R, resp, tau, MODELS[m])
        yh = _fit_predict(X[ok_tr], ytr, X[ok_te])
        out[m] = r2(yte, yh)
    return out

def group_folds(groups, n, seed=0):
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    parts = np.array_split(ug, n)
    return [np.isin(groups, p) for p in parts]

def nested_cv(R, taus, lags, resp, n_outer=5, n_inner=3, seed=0, event=None):
    """Outer group-blocked CV; (lag, tau) picked in inner CV by the combined model's gain."""
    groups = R["group"]; folds = group_folds(groups, n_outer, seed)
    rows = []
    for fi, te in enumerate(folds):
        tr = ~te
        inner = group_folds(groups[tr], n_inner, seed + 1 + fi)
        best, bestv = None, -np.inf
        for li, L in enumerate(lags):
            for tau in taus:
                v = []
                for ite in inner:
                    itr_m = tr.copy(); ite_m = np.zeros_like(tr)
                    idx = np.nonzero(tr)[0]; ite_m[idx[ite]] = True; itr_m[idx[ite]] = False
                    sc = score_split(R, itr_m, ite_m, resp, li, tau, models=("B", "SC"))
                    v.append(sc["SC"] - sc["B"])
                if np.mean(v) > bestv:
                    bestv, best = np.mean(v), (li, tau)
        li, tau = best
        sc = score_split(R, tr, te, resp, li, tau)
        row = dict(fold=fi, lag=lags[li], tau=tau, n_test=int(te.sum()), **{f"R2_{m}": v for m, v in sc.items()})
        if event is not None and (te & event).sum() > 200:
            sce = score_split(R, tr, te, resp, li, tau, mask_te=event)
            row.update({f"R2ev_{m}": v for m, v in sce.items()})
        rows.append(row)
    return rows

def grid_cv(R, taus, lags, resp, n_outer=5, seed=0):
    """Outer CV at every (lag, tau) -- for robustness reporting."""
    groups = R["group"]; folds = group_folds(groups, n_outer, seed)
    rows = []
    for li, L in enumerate(lags):
        for tau in taus:
            for fi, te in enumerate(folds):
                sc = score_split(R, ~te, te, resp, li, tau)
                rows.append(dict(lag=L, tau=tau, fold=fi, **{f"R2_{m}": v for m, v in sc.items()}))
    return rows


# ---------------------------------------------------------------- dataset driver
def rows_for_trials(trials, cfg, shift_null=False, seed=0):
    """trials: list of dicts with P (T,N,3), dt, name, walls (callable or None), ell.
    cfg: dict with win_s, k, taus_s, lags_s, sample_s, block_s, vmin_frac, d_ref.
    Returns concatenated rows with 'group' (trial x time block) and 'trial' ids."""
    rng = np.random.default_rng(seed)
    rows, groups, trial_ids = [], [], []
    for ti, tr in enumerate(trials):
        dt = tr["dt"]; K = kinematics(tr["P"], dt, cfg["win_s"])
        taus = sorted(set(max(1, int(round(x / dt))) for x in cfg["taus_s"]))
        lags = [max(1, int(round(x / dt))) for x in cfg["lags_s"]]
        smed = np.nanmedian(K["s"]); vmin = cfg["vmin_frac"] * smed
        step = max(1, int(round(cfg["sample_s"] / dt)))
        T = K["s"].shape[0]
        frames = np.arange(K["win"] + max(taus), T - max(lags), step)
        shift = int(rng.integers(T // 4, 3 * T // 4)) if shift_null else 0
        R = build_rows(K, frames, cfg["k"], taus, lags, vmin, walls=tr.get("walls"), ell=tr.get("ell", 1.0),
                       shift=shift, d_ref=tr.get("d_ref", cfg.get("d_ref", 1.0)))
        if R is None: continue
        # rename tau-keyed arrays to tau index so trials with different dt line up
        for name in ["turn", "speed"]:
            for qi, tau in enumerate(taus):
                R[f"C_{name}_q{qi}"] = R.pop(f"C_{name}_{tau}"); R[f"Sh_{name}_q{qi}"] = R.pop(f"Sh_{name}_{tau}")
        for qi, tau in enumerate(taus):
            for nm in ["los", "E", "Om"]:
                R[f"raw_{nm}_q{qi}"] = R.pop(f"raw_{nm}_{tau}")
        blk = (R["frame"] * dt // cfg["block_s"]).astype(int)
        R["trial"] = np.full(len(blk), ti)
        rows.append(R); groups.append(ti * 100000 + blk)
    keys = rows[0].keys()
    out = {k_: np.concatenate([r[k_] for r in rows]) for k_ in keys}
    out["group"] = np.concatenate(groups)
    return out

def subsample(R, nmax, seed=0):
    n = len(R["group"])
    if n <= nmax: return R
    idx = np.sort(np.random.default_rng(seed).choice(n, nmax, replace=False))
    return {k_: v[idx] for k_, v in R.items()}


def null_index(R, seed=0):
    """Row index that pairs each row with social features from the same focal individual
    in the same trial at a distant time (rows rolled by half the individual's record)."""
    idx = np.arange(len(R["frame"]))
    key = R["trial"].astype(np.int64) * 1000000 + R["focal"].astype(np.int64)
    order = np.lexsort((R["frame"], key))
    k_sorted = key[order]
    starts = np.r_[0, np.nonzero(np.diff(k_sorted))[0] + 1, len(order)]
    out = idx.copy()
    for a, b in zip(starts[:-1], starts[1:]):
        seg = order[a:b]
        if len(seg) > 2:
            out[seg] = np.roll(seg, len(seg) // 2)
    return out

def apply_null(R, seed=0):
    """Copy of R whose social (S, C, Sh) features are taken from distant times."""
    j = null_index(R, seed)
    Q = dict(R)
    for k_ in R:
        if k_.startswith(("S_", "C_", "Sh_")):
            Q[k_] = R[k_][j]
    return Q
