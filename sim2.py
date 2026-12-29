"""sim2.py -- revision-2 calibration generators (2D agents with known rules) and observation models.

Generators (speed s0 = 1 length unit per s; internal step 1/120 s, recorded at 60 Hz):
  state        zonal state rule of revision 1 (repulsion, alignment, attraction), no collective turns
  state_delay  alignment and attraction to neighbours' state 0.1 s earlier, turning inertia
               (relaxation time 0.25 s) and leader-started collective turns
  state_dist   distance-weighted alignment (Cucker-Smale-like, weight d0/d) with attraction and
               leader-started turns
  common       no coupling at all: every agent follows a common turning wave that travels through
               the group from front to back (wave evaluated at each agent's initial offset), plus
               independent turning noise
  change       rate rule of revision 1 (neighbour turning, line-of-sight rotation, expansion),
               no cohesion term
  copy         turn copying (neighbour turning rate) with weak alignment, weak cohesion,
               short-range repulsion and leader-started turns (a mixed rule led by neighbour turning)
Leader-started turns: events at rate 0.25 per s; a random agent and its two nearest neighbours add
+-1.5 rad/s to their target turning rate for 1.5 s.
"""
import numpy as np
from pipeline import wrap

DT = 1.0 / 120.0
REC = 2                                  # record every second step: 60 Hz


def _neigh(x, k):
    dx = x[None, :, 0] - x[:, None, 0]; dy = x[None, :, 1] - x[:, None, 1]
    d = np.hypot(dx, dy); np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, 1)[:, :k]; rows = np.arange(len(x))[:, None]
    return nb, d[rows, nb], dx[rows, nb], dy[rows, nb]


def simulate(gen, N=20, T_s=200.0, k=7, seed=0):
    rng = np.random.default_rng(seed)
    nsteps = int(round(T_s / DT))
    if gen == "common":
        g = rng.normal(0, 0.35, (N, 2)); x = np.c_[g[:, 0] * 2.0, g[:, 1] * 2.0]
        psi = rng.normal(0, 0.05, N)
    else:
        x = rng.normal(0, 1.0, (N, 2)); psi = rng.normal(0, 0.3, N)
    s = np.ones(N); om = np.zeros(N); s0 = 1.0; Ts = 0.5; sig_s = 0.3
    Tr = {"state": 0.15, "change": 0.15}.get(gen, 0.25)
    sig_om = 0.1 if gen == "common" else 0.25           # turning noise (rad/s per sqrt s, scaled below)
    hist = []                                           # for delayed rules
    delay = int(round(0.1 / DT))
    lead_until = np.zeros(N); lead_dir = np.zeros(N)
    # common wave: angular rate A sin(2 pi f (t - xi / c)), xi = initial offset along travel
    A, f, c = 0.9, rng.uniform(0.2, 0.5), 2.0
    xi0 = x[:, 0] - x[:, 0].mean()
    rec = []
    for step in range(nsteps):
        t = step * DT
        v = np.c_[np.cos(psi), np.sin(psi)] * s[:, None]
        if gen != "common":
            nb, dd, ddx, ddy = _neigh(x, k)
            th = wrap(np.arctan2(ddy, ddx) - psi[:, None]); ph = wrap(psi[nb] - psi[:, None])
        a = np.zeros(N)
        if gen == "state":
            rep = dd < 0.4; att = np.clip((dd - 0.4) / 1.0, 0, 1.5)
            u = np.where(rep, -np.sin(th) * 3.0, 2.0 * np.sin(ph) + 3.0 * np.sin(th) * att).mean(1)
            a = (np.cos(th) * np.tanh(dd - 1.0)).mean(1) * 0.8
        elif gen in ("state_delay", "state_dist"):
            if gen == "state_delay":
                hist.append((x.copy(), psi.copy()))
                if len(hist) > delay + 1: hist.pop(0)
                xo, po = hist[0]
                ddx_o = xo[nb, 0] - xo[:, None, 0]; ddy_o = xo[nb, 1] - xo[:, None, 1]
                dd_o = np.hypot(ddx_o, ddy_o)
                th_o = wrap(np.arctan2(ddy_o, ddx_o) - po[:, None]); ph_o = wrap(po[nb] - po[:, None])
                al = np.sin(ph_o); att = np.sin(th_o) * np.clip((dd_o - 0.5) / 0.5, -1.0, 1.5)
            else:
                al = np.sin(ph) * np.clip(0.5 / dd, 0, 3.0); att = np.sin(th) * np.clip((dd - 0.5) / 0.5, -1.0, 1.5)
            u = (2.0 * al + 1.5 * att).mean(1)
            a = (np.cos(th) * np.tanh((dd - 0.6) / 0.5)).mean(1) * 0.8
        elif gen == "common":
            u = A * np.sin(2 * np.pi * f * (t - (-xi0) / c))      # front (larger xi) turns first
        elif gen == "change":
            dvx = v[nb, 0] - v[:, None, 0]; dvy = v[nb, 1] - v[:, None, 1]
            los = (ddx * dvy - ddy * dvx) / dd ** 2; E = -(ddx * dvx + ddy * dvy) / dd ** 2
            u = (1.0 * np.tanh(om[nb] / 1.5) + 2.5 * np.cos(th) * np.tanh(los / 0.5) - 1.6 * np.sin(th) * np.tanh(E / 0.5)).mean(1)
            a = (np.cos(th) * np.tanh(-E / 0.5)).mean(1) * 0.8
        elif gen == "copy":
            dvx = v[nb, 0] - v[:, None, 0]; dvy = v[nb, 1] - v[:, None, 1]
            E = -(ddx * dvx + ddy * dvy) / dd ** 2
            cx = ddx.mean(1); cy = ddy.mean(1)
            coh = 0.4 * np.sin(wrap(np.arctan2(cy, cx) - psi))
            rep = (np.where(dd < 0.3, -np.sin(th), 0.0)).mean(1) * 3.0
            u = 1.0 * np.tanh(om[nb] / 1.0).mean(1) + 0.6 * np.sin(ph).mean(1) + coh + rep
            a = (np.cos(th) * np.tanh(-E / 0.5)).mean(1) * 0.8 + 0.3 * np.tanh(np.hypot(cx, cy) - 0.6) * np.cos(wrap(np.arctan2(cy, cx) - psi))
        else:
            raise ValueError(gen)
        if gen in ("state_delay", "state_dist", "copy"):
            if rng.random() < 0.25 * DT:                       # an agent and its two nearest neighbours start a turn
                i = rng.integers(N); grp = np.r_[i, nb[i, :2]]
                lead_until[grp] = t + 1.5; lead_dir[grp] = rng.choice([-1.0, 1.0])
            u = u + np.where(lead_until > t, 1.5 * lead_dir, 0.0)
        om += DT * (u - om) / Tr + np.sqrt(DT) * sig_om * rng.normal(size=N) / Tr
        psi = wrap(psi + om * DT)
        s += DT * ((s0 - s) / Ts + a) + np.sqrt(DT) * sig_s * rng.normal(size=N)
        s = np.clip(s, 0.3, 2.5)
        x = x + np.c_[np.cos(psi), np.sin(psi)] * s[:, None] * DT
        if step % REC == 0:
            rec.append(x.copy())
    P = np.array(rec)
    return np.concatenate([P, np.zeros(P.shape[:2] + (1,))], -1), DT * REC


def observe(P, model, sigma, rng, step=None, corr_frames=0.0):
    """Add observation error to clean positions P (T, N, 3), planar.
    model: 'white' (independent Gaussian, s.d. sigma); 'quant' (white, then rounding to a grid of
    `step`); 'corr' (Gaussian error smoothed over corr_frames frames, rescaled to marginal s.d. sigma);
    'quant_corr' (correlated error, then rounding)."""
    Q = P.copy()
    if sigma > 0:
        if model in ("white", "quant"):
            Q[..., :2] += rng.normal(0, sigma, P[..., :2].shape)
        elif model in ("corr", "quant_corr"):
            e = rng.normal(0, 1.0, P[..., :2].shape)
            L = int(np.ceil(4 * corr_frames)); kx = np.exp(-0.5 * (np.arange(-L, L + 1) / corr_frames) ** 2); kx /= kx.sum()
            from scipy.ndimage import convolve1d
            e = convolve1d(e, kx, axis=0, mode="nearest"); e /= e.std()
            Q[..., :2] += sigma * e
    if model in ("quant", "quant_corr") and step:
        Q[..., :2] = np.round(Q[..., :2] / step) * step
    return Q
