"""pipeline2.py -- revision-2 core: per-neighbour primitives, model designs and scoring.

Rows are built once per recording as primitives (bearing, heading difference, distances, speeds,
optic-flow rates, neighbour turning, lagged state, focal motion, walls, group turning) for up to
`kmax` ranked neighbours. Every model is then assembled from these primitives, so all models in a
comparison are scored on identical rows. All predictors at time t use data at or before t (causal
Savitzky-Golay filter); every response uses only raw positions after t.
"""
import numpy as np
from scipy.signal import savgol_coeffs
from pipeline import wrap, odd_int, causal_sg, kinematics

F32 = np.float32


def kinematics2(P, dt, win_s):
    """Causal kinematics, plus 3D velocity and focal turning at 2x and 4x the window."""
    K = kinematics(P, dt, win_s)
    K["v3"] = causal_sg(P, K["win"], 2, 1, dt)
    for m in (2, 4):
        K[f"omega_{m}w"] = kinematics(P, dt, m * win_s)["omega"]
    return K


def group_turn(K, tau_s=0.2):
    """|angular velocity of the mean heading of all moving individuals| per frame (causal)."""
    dt = K["dt"]
    ok = np.isfinite(K["psi"]) & (K["s"] > 0)
    u = np.where(ok[..., None], np.stack([np.cos(K["psi"]), np.sin(K["psi"])], -1), 0.0).sum(1)
    Psi = np.arctan2(u[:, 1], u[:, 0]); lag = max(1, int(round(tau_s / dt)))
    Om = np.full(len(Psi), np.nan); Om[lag:] = np.abs(wrap(Psi[lag:] - Psi[:-lag])) / (lag * dt)
    return Om


def build_prims(K, frames, kmax, taus, lags, vmin, d_ref, walls=None, ell=1.0, corridor=None,
                eligibility="past", front_only=False, motion_state=None, shift=0, chunk=300, k_lag=3,
                vmin_future=True):
    """Primitives for one recording.
    K: kinematics2 dict; frames: candidate focal frames; taus, lags: frames; kmax: neighbours kept.
    eligibility: 'past' = a neighbour must be tracked at t and at t - tau for every tau (needed for
    lagged-state and finite-difference models); 'inst' = only at t.
    corridor: lateral centre of a straight corridor (y), or None.
    shift: neighbours taken `shift` frames later (circularly): the shifted-neighbour null."""
    pos, s, psi, om, at = K["pos"], K["s"], K["psi"], K["omega"], K["at"]
    v3 = K["v3"]; T, N = s.shape; dt = K["dt"]
    tmax = max(taus); lmax = max(lags) + K["win"] + 2
    frames = np.asarray([f for f in frames if f - tmax >= 0 and f + lmax < T])
    vmin_f = np.broadcast_to(np.asarray(vmin, float), (T,))
    okk = np.isfinite(pos).all(-1) & np.isfinite(psi) & np.isfinite(s) & (s > vmin_f[:, None])
    dref_f = np.broadcast_to(np.asarray(d_ref, float), (T,))
    keys_r = ["th", "ph", "r", "d3", "sj", "los", "E", "E3", "Om"]
    keys_l = [f"{nm}_q{q}" for q in range(len(taus)) for nm in ["th", "ph", "r", "los", "E", "Om", "d3"]]
    out = {k: [] for k in ["frame", "focal", "n_nb"] + keys_r + keys_l}
    foc = {k: [] for k in ["om_i", "s_i", "at_i", "om_2w", "om_4w", "psi_i", "y_c", "G_all", "G_loc", "state_i", "state_nb"]
           + [f"om_i_q{q}" for q in range(len(taus))] + [f"s_i_q{q}" for q in range(len(taus))]
           + [f"at_i_q{q}" for q in range(len(taus))]}
    wl = []; resp = {k: [] for k in ["y_turn", "y_speed", "y_turn_g", "y_speed_g"]}
    c0 = 0
    while c0 < len(frames):
        fr = frames[c0:c0 + chunk]
        frn = (fr + shift) % T
        foc_ok = okk[fr]
        nb_ok = okk[frn].copy()
        if eligibility == "past":
            for tau in taus:
                nb_ok &= okk[(frn - tau) % T] if shift else okk[fr - tau]
        act = np.nonzero(foc_ok.any(0) | nb_ok.any(0))[0]; Na = len(act)
        if len(fr) > 1 and len(fr) * Na * Na > 2.0e7:
            chunk = max(1, int(2.0e7 // max(1, Na * Na))); continue
        c0 += len(fr)
        if Na < 4:
            continue
        fo = foc_ok[:, act]; no = nb_ok[:, act]
        Pi = pos[fr][:, act]; Pj = pos[frn][:, act]
        D = np.linalg.norm(Pi[:, :, None, :] - Pj[:, None, :, :], axis=-1)        # 3D (or planar) distance
        D = np.where(no[:, None, :] & (D > 0.02 * dref_f[fr][:, None, None]), D, np.inf)
        D[:, np.arange(Na), np.arange(Na)] = np.inf
        if front_only:
            dxy = Pj[:, None, :, :2] - Pi[:, :, None, :2]
            ang = wrap(np.arctan2(dxy[..., 1], dxy[..., 0]) - psi[fr][:, act][:, :, None])
            D = np.where(np.cos(ang) > 0, D, np.inf)
        kk = min(kmax, Na - 1)
        idx = np.argsort(D, -1)[..., :kk]
        dsel = np.take_along_axis(D, idx, -1)
        good = fo & np.isfinite(dsel[..., :3]).all(-1)
        ci, ia = np.nonzero(good)
        if len(ci) == 0:
            continue
        ii = act[ia]; jj = act[idx[ci, ia]]; fin = np.isfinite(dsel[ci, ia])           # (n,kk)
        jj = np.where(fin, jj, act[0])
        if kk < kmax:
            pad = kmax - kk
            jj = np.c_[jj, np.full((len(jj), pad), act[0])]; fin = np.c_[fin, np.zeros((len(fin), pad), bool)]
        f0 = fr[ci]; fj = frn[ci]
        psi_i = psi[f0, ii]; xi = pos[f0, ii]; si = s[f0, ii]
        xj = pos[fj[:, None], jj]; psij = psi[fj[:, None], jj]; sj = s[fj[:, None], jj]
        dvec = xj - xi[:, None, :]
        d3 = np.linalg.norm(dvec, axis=-1)
        rr = dvec[..., :2]; rh = np.hypot(rr[..., 0], rr[..., 1])
        alpha = np.arctan2(rr[..., 1], rr[..., 0])
        th = wrap(alpha - psi_i[:, None]); ph = wrap(psij - psi_i[:, None])
        vi = si[:, None, None] * np.stack([np.cos(psi_i), np.sin(psi_i)], -1)[:, None, :]
        vj = sj[..., None] * np.stack([np.cos(psij), np.sin(psij)], -1)
        dvv = vj - vi; dh2 = rh ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            los = (rr[..., 0] * dvv[..., 1] - rr[..., 1] * dvv[..., 0]) / dh2
            E = -(rr[..., 0] * dvv[..., 0] + rr[..., 1] * dvv[..., 1]) / dh2
            dv3 = v3[fj[:, None], jj] - v3[f0, ii][:, None, :]
            E3 = -np.sum(dvec * dv3, -1) / d3 ** 2
        Om = om[fj[:, None], jj]
        prim = dict(th=th, ph=ph, r=rh, d3=d3, sj=sj, los=los, E=E, E3=E3, Om=Om)
        for k_ in keys_r:
            a_ = np.where(fin, prim[k_], np.nan).astype(F32); out[k_].append(a_)
        # lagged state and finite differences (same neighbour identities, ranks 1..k_lag)
        jl = jj[:, :k_lag]; finl = fin[:, :k_lag]
        for q, tau in enumerate(taus):
            f0t = f0 - tau; fjt = (fj - tau) % T if shift else fj - tau
            xi_t = pos[f0t, ii]; psi_i_t = psi[f0t, ii]
            xj_t = pos[fjt[:, None], jl]; psij_t = psi[fjt[:, None], jl]
            dvec_t = xj_t - xi_t[:, None, :]; rr_t = dvec_t[..., :2]
            rh_t = np.hypot(rr_t[..., 0], rr_t[..., 1]); al_t = np.arctan2(rr_t[..., 1], rr_t[..., 0])
            d3_t = np.linalg.norm(dvec_t, axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                lag = dict(th=wrap(al_t - psi_i_t[:, None]), ph=wrap(psij_t - psi_i_t[:, None]), r=rh_t,
                           los=wrap(alpha[:, :k_lag] - al_t) / (tau * dt),
                           E=-(rh[:, :k_lag] - rh_t) / (tau * dt * rh[:, :k_lag]),
                           Om=wrap(psij[:, :k_lag] - psij_t) / (tau * dt),
                           d3=-(d3[:, :k_lag] - d3_t) / (tau * dt * d3[:, :k_lag]))
            for nm, a_ in lag.items():
                out[f"{nm}_q{q}"].append(np.where(finl, a_, np.nan).astype(F32))
            foc[f"om_i_q{q}"].append(om[f0t, ii]); foc[f"s_i_q{q}"].append(s[f0t, ii]); foc[f"at_i_q{q}"].append(at[f0t, ii])
        # focal motion
        foc["om_i"].append(om[f0, ii]); foc["s_i"].append(si); foc["at_i"].append(at[f0, ii])
        foc["om_2w"].append(K["omega_2w"][f0, ii]); foc["om_4w"].append(K["omega_4w"][f0, ii])
        foc["psi_i"].append(psi_i)
        foc["y_c"].append(xi[:, 1] - corridor if corridor is not None else np.zeros(len(f0)))
        # group turning excluding the focal individual and its three nearest neighbours
        omf = np.where(okk[fj], om[fj], np.nan)                                  # (n,N) at neighbours' frame
        excl = np.zeros_like(omf, bool); excl[np.arange(len(f0)), ii] = True
        for c in range(3):
            excl[np.arange(len(f0)), jj[:, c]] = True
        with np.errstate(invalid="ignore"):
            G_all = np.nanmean(np.where(excl, np.nan, omf), 1)
            loc = np.where(fin[:, 3:9], Om[:, 3:9], np.nan) if kmax >= 9 else np.full((len(f0), 1), np.nan)
            G_loc = np.nanmean(loc, 1) if np.isfinite(loc).any() else np.full(len(f0), np.nan)
        foc["G_all"].append(G_all); foc["G_loc"].append(G_loc)
        if motion_state is not None:
            foc["state_i"].append(motion_state[f0, ii]); foc["state_nb"].append(motion_state[fj[:, None], jj[:, :3]])
        else:
            foc["state_i"].append(np.full(len(f0), np.nan)); foc["state_nb"].append(np.full((len(f0), 3), np.nan))
        if walls is not None:
            wl.append(np.stack([np.stack([thw, np.exp(-np.clip(dw, 0, None) / ell)], -1)
                                for thw, dw in walls(xi[:, :2], psi_i)], 1))            # (n, n_walls, 2)
        out["frame"].append(f0); out["focal"].append(ii); out["n_nb"].append(fin.sum(1))
        # responses: quadratic fitted to raw focal positions in (t+g, t+g+W], g = 0 and g = filter length
        for g, sfx in [(0, ""), (K["win"], "_g")]:
            yt, ys = [], []
            for L in lags:
                Wn = max(L, 5)
                c1 = savgol_coeffs(Wn, 2, deriv=1, delta=dt, pos=Wn // 2, use="dot")
                c2 = savgol_coeffs(Wn, 2, deriv=2, delta=dt, pos=Wn // 2, use="dot")
                fut = K["raw"][f0[:, None] + 1 + g + np.arange(Wn)[None, :], ii[:, None]]
                vf = np.einsum("nwd,w->nd", fut, c1); af = np.einsum("nwd,w->nd", fut, c2)
                sf = np.hypot(vf[:, 0], vf[:, 1])
                with np.errstate(invalid="ignore", divide="ignore"):
                    omf_ = (vf[:, 0] * af[:, 1] - vf[:, 1] * af[:, 0]) / sf ** 2
                    atf = (vf[:, 0] * af[:, 0] + vf[:, 1] * af[:, 1]) / sf
                okf = np.isfinite(omf_) & ((sf > vmin_f[f0]) if vmin_future else (sf > 0))
                yt.append(np.where(okf, omf_, np.nan)); ys.append(np.where(okf, atf, np.nan))
            resp["y_turn" + sfx].append(np.stack(yt, 1)); resp["y_speed" + sfx].append(np.stack(ys, 1))
    if not out["frame"]:
        return None
    R = {k: np.concatenate(v) for k, v in out.items()}
    R.update({k: np.concatenate(v) for k, v in foc.items()})
    R.update({k: np.concatenate(v).astype(F32) for k, v in resp.items()})
    if wl:
        R["walls"] = np.concatenate(wl).astype(F32)
    return R


def concat(rows):
    keys = rows[0].keys()
    return {k: np.concatenate([r[k] for r in rows]) for k in keys}


def subsample_by(R, nmax_per, key="trial", seed=0):
    """Keep at most nmax_per rows per recording (balanced cap)."""
    rng = np.random.default_rng(seed); keep = []
    for g in np.unique(R[key]):
        ix = np.nonzero(R[key] == g)[0]
        keep.append(ix if len(ix) <= nmax_per else np.sort(rng.choice(ix, nmax_per, replace=False)))
    keep = np.sort(np.concatenate(keep))
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(R[key]) else v) for k, v in R.items()}


# ------------------------------------------------------------------ designs
def _ranks(spec):
    """'OM' -> ranks 0,1,2; 'OM@9-11' -> ranks 9,10,11 (0-based)."""
    if "@" in spec:
        name, rg = spec.split("@"); a, b = rg.split("-"); return name, list(range(int(a), int(b) + 1))
    return spec, [0, 1, 2]


def block(R, spec, resp, W_s=None):
    """Return (X, parity) for one block. parity: +1 even, -1 odd under reflection."""
    name, rk = _ranks(spec)
    th = lambda: R["th"][:, rk].astype(float); ph = lambda: R["ph"][:, rk].astype(float)
    g = lambda: np.log(R["r"][:, rk] / R["d_ref"][:, None])
    sh = lambda: R["sj"][:, rk] / R["s_ref"][:, None]
    si = R["s_i"] / R["s_ref"]
    inv = lambda: R["d_ref"][:, None] / R["r"][:, rk]
    cols, par = [], []

    def add(a, p):
        a = np.asarray(a, float); a = a if a.ndim == 2 else a[:, None]
        cols.append(a); par.extend([p] * a.shape[1])

    turn = resp == "turn"
    if name == "B":
        if turn:
            add(R["om_i"], -1); add(R["om_i"] * si, -1)
            if "walls" in R:
                for w in range(R["walls"].shape[1]):
                    sw, ew = np.sin(R["walls"][:, w, 0]), R["walls"][:, w, 1]
                    add(sw * ew, -1); add(sw, -1); add(sw * si, -1)
            if R.get("is_corridor", False):
                add(np.sin(R["psi_i"]), -1); add(R["y_c"], -1); add(np.sin(R["psi_i"]) * si, -1)
        else:
            add(si, 1); add(R["at_i"], 1)
            if "walls" in R:
                for w in range(R["walls"].shape[1]):
                    cw, ew = np.cos(R["walls"][:, w, 0]), R["walls"][:, w, 1]
                    add(cw * ew, 1); add(ew, 1)
            if R.get("is_corridor", False):
                add(np.cos(R["psi_i"]), 1); add(np.abs(R["y_c"]), 1)
    elif name == "B0":                      # revision-1 baseline (no speed or corridor terms)
        if turn:
            add(R["om_i"], -1)
            if "walls" in R:
                for w in range(R["walls"].shape[1]):
                    sw, ew = np.sin(R["walls"][:, w, 0]), R["walls"][:, w, 1]
                    add(sw * ew, -1); add(sw, -1)
        else:
            add(si, 1); add(R["at_i"], 1)
            if "walls" in R:
                for w in range(R["walls"].shape[1]):
                    cw, ew = np.cos(R["walls"][:, w, 0]), R["walls"][:, w, 1]
                    add(cw * ew, 1); add(ew, 1)
    elif name == "MS":                      # focal turning over 2x and 4x the filter window
        add(R["om_2w"], -1 if turn else 1); add(R["om_4w"], -1 if turn else 1)
    elif name == "H":                       # focal history
        if turn:
            for q in range(3): add(R[f"om_i_q{q}"], -1)
        else:
            for q in range(3): add(R[f"s_i_q{q}"] / R["s_ref"], 1); add(R[f"at_i_q{q}"], 1)
    elif name == "S0":                      # configuration: bearing, heading difference, distance
        if turn: add(np.sin(th()), -1); add(np.sin(ph()), -1); add(np.sin(th()) * g(), -1)
        else: add(np.cos(th()), 1); add(np.cos(ph()), 1); add(np.cos(th()) * g(), 1)
    elif name == "SV":                      # configuration plus speed- and distance-weighted terms
        if turn:
            add(np.sin(th()), -1); add(np.sin(ph()), -1); add(np.sin(th()) * g(), -1)
            add(inv() * sh() * np.sin(ph()), -1); add(inv() * sh() * np.sin(ph() - 2 * th()), -1)
            add(inv() * si[:, None] * np.sin(2 * th()), -1)
        else:
            add(np.cos(th()), 1); add(np.cos(ph()), 1); add(np.cos(th()) * g(), 1)
            add(inv() * sh() * np.cos(ph()), 1); add(inv() * sh() * np.cos(ph() - 2 * th()), 1)
            add(inv() * si[:, None], 1); add(inv() * si[:, None] * np.cos(2 * th()), 1)
    elif name == "S3":                      # configuration with 3D distance (jackdaw sensitivity)
        g3 = np.log(R["d3"][:, rk] / R["d_ref"][:, None])
        if turn: add(np.sin(th()), -1); add(np.sin(ph()), -1); add(np.sin(th()) * g3, -1)
        else: add(np.cos(th()), 1); add(np.cos(ph()), 1); add(np.cos(th()) * g3, 1)
    elif name == "OF":                      # optic flow: line-of-sight rotation and expansion
        los, E = R["los"][:, rk], R["E"][:, rk]
        if turn: add(np.cos(th()) * los, -1); add(np.sin(th()) * E, -1)
        else: add(np.sin(th()) * los, 1); add(np.cos(th()) * E, 1)
    elif name == "OF3":                     # optic flow with 3D expansion
        los, E = R["los"][:, rk], R["E3"][:, rk]
        if turn: add(np.cos(th()) * los, -1); add(np.sin(th()) * E, -1)
        else: add(np.sin(th()) * los, 1); add(np.cos(th()) * E, 1)
    elif name == "OM":                      # neighbour turning rate
        if turn: add(R["Om"][:, rk], -1)
        else: add(np.sin(th()) * R["Om"][:, rk], 1)
    elif name in ("OMf", "OMb"):           # neighbour turning, neighbours ahead / behind only
        front = np.cos(th()) > 0; m = front if name == "OMf" else ~front
        add(np.where(m, R["Om"][:, rk], 0.0), -1)
    elif name == "EGO":                     # body-frame rates
        los, E, Om = R["los"][:, rk], R["E"][:, rk], R["Om"][:, rk]; w = R["om_i"][:, None]
        add(np.cos(th()) * (los - w), -1); add(np.cos(ph()) * (Om - w), -1); add(np.sin(th()) * E, -1)
    elif name.startswith("SH"):             # lagged configuration at t - tau, all three tau
        for q in range(3):
            tq, pq = R[f"th_q{q}"][:, rk].astype(float), R[f"ph_q{q}"][:, rk].astype(float)
            gq = np.log(R[f"r_q{q}"][:, rk] / R["d_ref"][:, None])
            if turn: add(np.sin(tq), -1); add(np.sin(pq), -1); add(np.sin(tq) * gq, -1)
            else: add(np.cos(tq), 1); add(np.cos(pq), 1); add(np.cos(tq) * gq, 1)
    elif name == "SF":                      # forecast configuration at t + W/2 (linear extrapolation)
        h = W_s / 2.0; w = R["om_i"][:, None]
        tf = th() + (R["los"][:, rk] - w) * h; pf = ph() + (R["Om"][:, rk] - w) * h
        gf = g() - R["E"][:, rk] * h
        if turn: add(np.sin(tf), -1); add(np.sin(pf), -1); add(np.sin(tf) * gf, -1)
        else: add(np.cos(tf), 1); add(np.cos(pf), 1); add(np.cos(tf) * gf, 1)
    elif name.startswith("FD"):             # finite-difference change over tau index q
        q = int(name[2:])
        los, E, Om = R[f"los_q{q}"][:, rk], R[f"E_q{q}"][:, rk], R[f"Om_q{q}"][:, rk]
        if turn: add(np.cos(th()) * los, -1); add(Om, -1); add(np.sin(th()) * E, -1)
        else: add(np.sin(th()) * los, 1); add(np.sin(th()) * Om, 1); add(np.cos(th()) * E, 1)
    elif name == "G":                       # mean turning of all others (focal and ranks 1-3 excluded)
        add(R["G_all"], -1 if turn else 1)
    elif name == "GL":                      # mean turning of ranks 4-9
        add(R["G_loc"], -1 if turn else 1)
    elif name == "PS":                      # primitives, state (for trees)
        add(np.sin(th()), -1); add(np.cos(th()), 1); add(np.sin(ph()), -1); add(np.cos(ph()), 1)
        add(g(), 1); add(sh(), 1)
    elif name == "PB":                      # primitives, baseline (for trees)
        add(R["om_i"], -1); add(si, 1)
        if "walls" in R:
            for w in range(R["walls"].shape[1]):
                add(np.sin(R["walls"][:, w, 0]), -1); add(np.cos(R["walls"][:, w, 0]), 1); add(R["walls"][:, w, 1], 1)
        if R.get("is_corridor", False):
            add(np.sin(R["psi_i"]), -1); add(np.cos(R["psi_i"]), 1); add(R["y_c"], -1)
    elif name == "POF":                     # primitives, optic flow
        add(R["los"][:, rk], -1); add(R["E"][:, rk], 1)
    elif name == "POM":
        add(R["Om"][:, rk], -1)
    else:
        raise ValueError(spec)
    return np.concatenate(cols, 1), np.array(par)


def design(R, specs, resp, W_s=None):
    Xs, ps = zip(*[block(R, s, resp, W_s) for s in specs])
    return np.concatenate(Xs, 1), np.concatenate(ps)


# ------------------------------------------------------------------ fitting
def clip_fit(Xtr, par, q=0.005):
    """Training-fold clipping thresholds: symmetric for odd columns, two-sided quantiles for even ones."""
    lo, hi = np.quantile(Xtr, [q, 1 - q], axis=0)
    odd = par < 0
    if odd.any():
        m = np.quantile(np.abs(Xtr[:, odd]), 1 - q, axis=0); lo[odd] = -m; hi[odd] = m
    return lo, hi


LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


class Prep:
    def __init__(self, Xtr, par):
        self.lo, self.hi = clip_fit(Xtr, par)
        Z = np.clip(Xtr, self.lo, self.hi); self.mu = Z.mean(0); self.sd = Z.std(0); self.sd[self.sd == 0] = 1

    def __call__(self, X):
        return (np.clip(X, self.lo, self.hi) - self.mu) / self.sd


def _solve(G, b, lam, n):
    P = lam * n * np.eye(G.shape[0]); P[0, 0] = 0.0
    return np.linalg.solve(G + P, b)


def fit_ridge(Xtr, ytr, par, lam=None, groups=None, lams=LAMS):
    """Ridge on clipped, standardised predictors (penalty lam * n, intercept unpenalised).
    The penalty is chosen by inner cross-validation over training recordings (leave one out, or
    four groups when there are more than four), from the Gram matrix of the whole training fold."""
    pp = Prep(Xtr, par); A1 = np.c_[np.ones(len(Xtr)), pp(Xtr)]
    G = A1.T @ A1; b = A1.T @ ytr; n = len(ytr)
    if lam is None:
        ug = np.unique(groups)
        parts = [[g] for g in ug] if len(ug) <= 4 else np.array_split(np.random.default_rng(0).permutation(ug), 4)
        sc = np.zeros(len(lams))
        for p in parts:
            te = np.isin(groups, p); At = A1[te]; yt = ytr[te]
            Gtr = G - At.T @ At; btr = b - At.T @ yt; ntr = n - te.sum()
            for li, lm in enumerate(lams):
                yh = At @ _solve(Gtr, btr, lm, ntr)
                sc[li] += 1 - np.sum((yt - yh) ** 2) / np.sum((yt - yt.mean()) ** 2)
        lam = lams[int(np.argmax(sc))]
    w = _solve(G, b, lam, n)
    return dict(pp=pp, w=w, lam=lam)


def predict(m, X):
    return np.c_[np.ones(len(X)), m["pp"](X)] @ m["w"]


def r2(y, yh):
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def winsor_y(ytr, yte, odd, q=0.005):
    if odd:
        m = np.quantile(np.abs(ytr), 1 - q); return np.clip(ytr, -m, m), np.clip(yte, -m, m)
    lo, hi = np.quantile(ytr, [q, 1 - q]); return np.clip(ytr, lo, hi), np.clip(yte, lo, hi)


def score(R, folds, resp, li, models, W_s, mask_te=None, mask_tr=None, ycol=None, lam=None, keep_coef=None):
    """models: {name: [block specs]}. Every model is scored on the same rows (finite in all blocks).
    Returns per-fold rows with R2_<name>, n_train, n_test, lam_<name>, and the pooled predictions."""
    y = R[ycol or ("y_" + resp)][:, li].astype(float)
    Xs = {m: design(R, sp, resp, W_s) for m, sp in models.items()}
    fin = np.isfinite(y)
    for X, _ in Xs.values():
        fin &= np.isfinite(X).all(1)
    rows, pooled = [], {m: [] for m in models}; pooled["y"] = []; pooled["fold"] = []
    for fi, te in enumerate(folds):
        tr = ~te & fin; tt = te & fin
        if mask_tr is not None: tr &= mask_tr
        if mask_te is not None: tt &= mask_te
        if tt.sum() < 50 or tr.sum() < 200:
            rows.append(dict(fold=fi, n_train=int(tr.sum()), n_test=int(tt.sum()))); continue
        ytr, yte = winsor_y(y[tr], y[tt], resp == "turn")
        row = dict(fold=fi, n_train=int(tr.sum()), n_test=int(tt.sum()))
        for m, (X, par) in Xs.items():
            fit = fit_ridge(X[tr], ytr, par, lam=lam, groups=R["trial"][tr])
            yh = predict(fit, X[tt]); row[f"R2_{m}"] = r2(yte, yh); row[f"lam_{m}"] = fit["lam"]
            pooled[m].append(yh)
            if keep_coef and m in keep_coef:
                # standardised weights of the requested block's columns (last block of the model)
                nlast = block(R, models[m][-1], resp, W_s)[0].shape[1]
                row[f"coef_{m}"] = fit["w"][-nlast:].tolist()          # standardised units
        pooled["y"].append(yte); pooled["fold"].append(np.full(len(yte), fi))
        rows.append(row)
    return rows, pooled, int(fin.sum())


def pooled_r2(pooled, m):
    """Variance-weighted out-of-sample R2: 1 - sum SSE / sum SST, each fold's SST about its own mean."""
    sse = sst = 0.0
    for y, yh in zip(pooled["y"], pooled[m]):
        sse += np.sum((y - yh) ** 2); sst += np.sum((y - y.mean()) ** 2)
    return 1 - sse / sst


def folds_by(groups, n_max=10, seed=0):
    ug = np.unique(groups)
    if len(ug) <= n_max:
        return [groups == g for g in ug]
    rng = np.random.default_rng(seed); perm = rng.permutation(ug)
    return [np.isin(groups, p) for p in np.array_split(perm, 5)]


def mirror(X, par):
    return X * par[None, :]


def gbm_score(R, folds, resp, li, models, W_s, ntrain=40000, seed=0):
    """Boosted trees on primitive inputs. Turning: trained on rows and their mirror images, and
    predictions antisymmetrised, f(x) = (g(x) - g(Mx)) / 2, so they are exactly odd. Number of
    trees chosen on one held-out training recording."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    rng = np.random.default_rng(seed)
    y = R["y_" + resp][:, li].astype(float)
    Xs = {m: design(R, sp, resp, W_s) for m, sp in models.items()}
    fin = np.isfinite(y)
    for X, _ in Xs.values():
        fin &= np.isfinite(X).all(1)
    rows = []
    for fi, te in enumerate(folds):
        tr_all = np.nonzero(~te & fin)[0]; tt = te & fin
        gtr = np.unique(R["trial"][tr_all]); vg = gtr[rng.integers(len(gtr))]
        val = tr_all[R["trial"][tr_all] == vg]; fit_ix = tr_all[R["trial"][tr_all] != vg]
        fit_ix = rng.choice(fit_ix, min(ntrain, len(fit_ix)), replace=False)
        val = rng.choice(val, min(ntrain // 4, len(val)), replace=False)
        row = dict(fold=fi, n_test=int(tt.sum()))
        for m, (X, par) in Xs.items():
            ytr, _ = winsor_y(y[fit_ix], y[fit_ix], resp == "turn")
            yv = y[val]; yte = y[tt]
            if resp == "turn":
                m_ = np.quantile(np.abs(y[fit_ix]), 0.995); yv = np.clip(yv, -m_, m_); yte = np.clip(yte, -m_, m_)
                Xf = np.r_[X[fit_ix], mirror(X[fit_ix], par)]; yf = np.r_[ytr, -ytr]
            else:
                lo, hi = np.quantile(y[fit_ix], [0.005, 0.995]); yv = np.clip(yv, lo, hi); yte = np.clip(yte, lo, hi)
                Xf, yf = X[fit_ix], ytr
            g = HGB(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=60,
                    early_stopping=False, random_state=seed).fit(Xf, yf)
            pv = lambda Z: (np.array(list(g.staged_predict(Z))) - np.array(list(g.staged_predict(mirror(Z, par))))) / 2 \
                if resp == "turn" else np.array(list(g.staged_predict(Z)))
            sv = pv(X[val]); best = int(np.argmax([r2(yv, p) for p in sv]))
            pt = pv(X[tt])[best]
            row[f"R2_{m}"] = r2(yte, pt); row[f"iters_{m}"] = best + 1
        rows.append(row)
    return rows


def null_rows(R):
    """Social primitives taken from the same focal individual and recording, rolled by half its record."""
    idx = np.arange(len(R["frame"]))
    key = R["trial"].astype(np.int64) * 10 ** 7 + R["focal"].astype(np.int64)
    order = np.lexsort((R["frame"], key)); ks = key[order]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1, len(order)]
    out = idx.copy(); shifted = np.zeros(len(idx), bool)
    for a, b in zip(starts[:-1], starts[1:]):
        seg = order[a:b]
        if len(seg) > 2:
            out[seg] = np.roll(seg, len(seg) // 2); shifted[seg] = True
    soc = ["th", "ph", "r", "d3", "sj", "los", "E", "E3", "Om", "G_all", "G_loc"] + \
          [k for k in R if k.split("_q")[0] in ("th", "ph", "r", "los", "E", "Om", "d3") and "_q" in k]
    Q = dict(R)
    for k in soc:
        Q[k] = R[k][out]
    return Q, shifted
