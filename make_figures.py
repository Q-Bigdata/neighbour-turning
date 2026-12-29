"""make_figures.py -- draw Figs 1-4 and Supplementary Figs 1-3 from result tables.
Usage: python make_figures.py <tables_dir> <sim_cache_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc
from matplotlib.colors import TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarise


def apply_figure_style(sizes=(9, 8, 7)):
    plt.rcParams.update({"font.size": sizes[0], "axes.labelsize": sizes[0], "axes.titlesize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titleweight": "normal", "axes.titlelocation": "left",
                         "legend.frameon": False, "pdf.fonttype": 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=plt.rcParams["font.size"] + 1,
            va="bottom", ha="left")

C_STATE, C_CHANGE, C_GREY = "#2B5C8A", "#C8641E", "#7A7A7A"
GENS = ["state", "state_delay", "state_dist", "common", "change", "copy"]
GL = {"state": "zonal state rule", "state_delay": "delayed alignment + collective turns",
      "state_dist": "distance-weighted alignment + turns", "common": "no coupling, shared turning wave",
      "change": "rate rule", "copy": "turn copying + weak alignment"}
GSHORT = {"state": "zonal state rule", "state_delay": "delayed alignment", "state_dist": "distance-weighted alignment",
          "common": "no interaction (shared wave)", "change": "rate rule", "copy": "turn copying"}
TSHORT = {"state": "zonal state", "state_delay": "delayed", "state_dist": "distance-weighted", "common": "no interaction",
          "change": "rate rule", "copy": "turn copying"}
GCLS = {"state": "state", "state_delay": "state", "state_dist": "state", "common": "none", "change": "rate", "copy": "rate"}
CLS = {"state": C_STATE, "none": "#6B6B6B", "rate": C_CHANGE}
OBS = ["none", "white_1x", "white_2x", "white_4x", "grid", "corr_grid"]
OL = {"none": "none", "white_1x": "white ×1", "white_2x": "white ×2", "white_4x": "white ×4", "grid": "1-cm grid",
      "corr_grid": "smoothed + grid"}
FLOCKS = ["DataS1_flock01", "DataS1_flock03", "DataS1_flock04", "DataS1_flock05", "DataS1_flock06"]


def paired(df, a, b):
    p = df.pivot_table(index="fold", columns="model", values="R2")
    return (p[a] - p[b]).dropna()


def calib_gain(cal, a, b, gen, ob, W=0.4):
    d = paired(cal[(cal.gen == gen) & (cal.obs == ob) & (cal.W == W)], a, b)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def calib_mat(cal, a, b, W=0.4):
    return np.array([[calib_gain(cal, a, b, g, o, W)[0] for o in OBS] for g in GENS])


def heat(ax, H, vmax, rows=True, fs=7, diverging=True):
    if diverging:
        im = ax.imshow(H, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    else:
        im = ax.imshow(np.clip(H, 0.0, vmax), cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H[i, j]; s = f"{v:.3f}"
            ax.text(j, i, "0.000" if s == "-0.000" else s, ha="center", va="center", fontsize=fs,
                    color="white" if abs(v) > 0.07 else "black")
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.tick_params(length=0)
    return im


def jd_per_flock(D, tag, exp, a, b, W=0.4):
    g = D[(D.species == "jackdaw") & (D.tag == tag) & (D.exp == exp) & (D.W == W) & (D.resp == "turn")]
    p = g.pivot_table(index="fold_label", columns="model", values="R2")
    return p if a is None else (p[a] - p[b])


def fig1(cal, calr, D, out):
    fw = [calib_gain(cal, "SVO", "SV", g, "grid") for g in GENS]
    rv = [calib_gain(calr, "SVO", "SV", g, "grid_rev") for g in GENS]
    jf = jd_per_flock(D, "main", "main", "SVO", "SV"); jr = jd_per_flock(D, "rev", "main", "SVO", "SV")
    H1 = calib_mat(cal, "SVO", "SV")
    fig = plt.figure(figsize=(7.2, 6.3))
    ax = fig.add_axes([0.0, 0.60, 0.30, 0.34]); ax.set_aspect("equal"); ax.axis("off")
    th, ph, r = np.deg2rad(40), np.deg2rad(25), 2.2
    xj, yj = r * np.cos(th), r * np.sin(th)
    ax.annotate("", xy=(1.1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k"))
    ax.annotate("", xy=(xj + np.cos(ph), yj + np.sin(ph)), xytext=(xj, yj), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=C_CHANGE))
    ax.plot([0, xj], [0, yj], "--", color="#6B6B6B", lw=0.9)
    ax.plot([xj, xj + 1.15], [yj, yj], ":", color="#6B6B6B", lw=0.8)
    ax.add_patch(Arc((0, 0), 1.5, 1.5, theta1=0, theta2=np.rad2deg(th), color="#333333", lw=0.9))
    ax.text(0.86, 0.22, r"$\theta$", fontsize=9)
    ax.add_patch(Arc((xj, yj), 1.7, 1.7, theta1=0, theta2=np.rad2deg(ph), color=C_CHANGE, lw=0.9))
    ax.text(xj + 0.95, yj + 0.12, r"$\varphi$", fontsize=9, color=C_CHANGE)
    ax.text(0.55, 0.95, r"$r$", fontsize=9, color="#333333")
    ax.add_patch(FancyArrowPatch((xj + 0.62, yj + 0.62), (xj + 0.12, yj + 0.92), connectionstyle="arc3,rad=0.4",
                                 arrowstyle="-|>", mutation_scale=8, color=C_CHANGE, lw=1))
    ax.text(xj - 0.45, yj + 1.02, r"$\Omega_j$", fontsize=9, color=C_CHANGE)
    ax.text(-0.15, -0.45, "focal $i$", fontsize=8); ax.text(xj + 0.05, yj - 0.42, "neighbour $j$", fontsize=8)
    ax.set_xlim(-0.3, 3.9); ax.set_ylim(-0.6, 2.85)
    fig.text(0.035, 0.972, "Inputs per neighbour", fontsize=9, va="top")
    fig.text(0.0, 0.972, "a", fontsize=10, fontweight="bold", va="top")
    fig.text(0.015, 0.565, "configuration: $\\theta$, $\\varphi$, $\\ln(r/\\bar d)$\n"
             "optic flow: $\\dot\\lambda$ (line of sight), $\\dot E=-\\dot r/r$\n"
             "$\\cos\\theta\\,\\dot\\lambda-\\sin\\theta\\,\\dot E=(s_j/r)\\sin\\varphi$\n"
             "neighbour turning $\\Omega_j$ needs acceleration", va="top", fontsize=7, linespacing=1.55)
    ax = fig.add_axes([0.66, 0.565, 0.33, 0.385])
    labs = [GL[g] for g in GENS] + ["jackdaw flocks (data)"]
    ys = np.arange(len(labs))[::-1]
    for i, g in enumerate(GENS):
        col = CLS[GCLS[g]]
        ax.errorbar(fw[i][0], ys[i] + 0.15, xerr=fw[i][1], fmt="o", color=col, ms=4.5, capsize=2, lw=1)
        ax.errorbar(rv[i][0], ys[i] - 0.15, xerr=rv[i][1], fmt="o", mfc="white", mec=col, color=col, ms=4.5, capsize=2, lw=1)
    ax.errorbar(jf.mean(), ys[-1] + 0.15, xerr=jf.std(ddof=1) / np.sqrt(len(jf)), fmt="D", color="k", ms=4.5, capsize=2, lw=1)
    ax.errorbar(jr.mean(), ys[-1] - 0.15, xerr=jr.std(ddof=1) / np.sqrt(len(jr)), fmt="D", mfc="white", mec="k", color="k", ms=4.5, capsize=2, lw=1)
    ax.axvline(0, color="#999999", lw=0.8, zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=7)
    for t, g in zip(ax.get_yticklabels(), GENS + ["jd"]): t.set_color(CLS[GCLS[g]] if g in GCLS else "k")
    ax.set_xlim(-0.012, 0.105); ax.set_xticks([0, 0.025, 0.05, 0.075, 0.1])
    ax.set_xlabel("gain from neighbour turning beyond\nconfiguration & velocities, $\\Delta R^2$")
    ax.plot([], [], "o", color="#444444", ms=4.5, label="time forward")
    ax.plot([], [], "o", mfc="white", mec="#444444", ms=4.5, label="time reversed")
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    ax.set_title("Jackdaw-like observation (60 Hz, 1-cm grid)", loc="right"); ax.margins(y=0.05)
    panel_letter(ax, "b", dx=-0.95, dy=1.02)
    ax = fig.add_axes([0.30, 0.075, 0.56, 0.33])
    im = heat(ax, H1, 0.12, diverging=False)
    ax.set_xticks(range(len(OBS))); ax.set_xticklabels([OL[o].replace(" + ", "\n+ ") for o in OBS], fontsize=7)
    ax.set_yticks(range(len(GENS))); ax.set_yticklabels([GL[g] for g in GENS], fontsize=7)
    for t, g in zip(ax.get_yticklabels(), GENS): t.set_color(CLS[GCLS[g]])
    ax.set_xlabel("observation model (white ×1 = jackdaw second-difference proxy)")
    ax.set_title("Gain from neighbour turning beyond configuration & velocities", loc="left")
    cax = fig.add_axes([0.885, 0.075, 0.015, 0.33])
    fig.colorbar(im, cax=cax, label="held-out $\\Delta R^2$", ticks=[0, 0.03, 0.06, 0.09, 0.12])
    panel_letter(ax, "c", dx=-0.52, dy=1.03)
    fig.savefig(out); plt.close(fig)


def spread(vals, mind):
    order = np.argsort(vals); y = np.array(vals, float)[order].copy()
    for i in range(1, len(y)):
        if y[i] - y[i - 1] < mind: y[i] = y[i - 1] + mind
    y += (np.array(vals)[order].mean() - y.mean())
    o = np.empty_like(y); o[order] = y; return o


def end_labels(ax, x, vals, labels, frac=0.06):
    lo, hi = ax.get_ylim(); ys = spread(list(vals), frac * (hi - lo))
    for yy, l in zip(ys, labels):
        ax.text(x, yy, l, va="center", fontsize=7, color="#555555")


def fig2(D, tables, out):
    lab = {f: "flock " + f[-1] for f in FLOCKS}
    p = jd_per_flock(D, "main", "main", None, None).loc[FLOCKS]
    comps = [("main", "main", "SVO", "SV", "configuration\n+ velocities"), ("main", "hist", "SHO", "SH", "state history"),
             ("main", "group", "BGO", "BG", "flock turning"), ("main", "ranks_nearfar", "BO_far_near", "BO_far", "far neighbours"),
             ("main", "hist", "SFO", "SF", "forecast\nconfig."), ("main", "gbm", "PSO", "PS", "boosted trees")]
    C2 = pd.DataFrame({c[4]: jd_per_flock(D, c[0], c[1], c[2], c[3]).loc[FLOCKS] for c in comps})
    n_sparse = len(C2.columns)
    dj_fp = os.path.join(tables, "jackdaw_dense_joint_results.csv")
    if os.path.isfile(dj_fp):
        dj = pd.read_csv(dj_fp)
        for ctr, col_lab in [("DenseH9+Near-DenseH9", "dense 0.15-s\nhistory"),
                             ("DenseH+BG+Near-DenseH+BG", "dense 0.4-s\nhist. + bg.")]:
            row = dj[(dj.label == "Main_std") & (dj.contrast == ctr)]
            if len(row):
                vals = json.loads(row.iloc[0]["per_fold"])
                C2[col_lab] = vals
    bands = ["BO_near", "BO_mid", "BO_far"]
    rk = jd_per_flock(D, "main", "ranks", None, None).loc[FLOCKS]
    rk = pd.DataFrame({b: rk[b] - rk["B"] for b in bands})
    fr = pd.DataFrame({"forward": jd_per_flock(D, "main", "main", "SVO", "SV").loc[FLOCKS],
                       "reversed": jd_per_flock(D, "rev", "main", "SVO", "SV").loc[FLOCKS]})
    ms = ["B", "S", "SV", "SVO"]; xl = ["own\nmotion", "+ config.", "+ config. &\nvelocities", "+ neighbour\nturning"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout="constrained")
    ax = axs[0, 0]
    for f in FLOCKS: ax.plot(range(4), p.loc[f, ms].values, "-o", color=C_GREY, lw=0.9, ms=3, alpha=0.9)
    ax.plot(range(4), p[ms].mean().values, "-o", color="k", lw=1.8, ms=4, zorder=5)
    ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_xlim(-0.3, 3.9)
    ax.set_ylabel("held-out $R^2$, turning in next 0.4 s"); ax.margins(y=0.08)
    ax.set_title("Absolute skill per held-out flock (black: mean)", loc="left")
    end_labels(ax, 3.12, [p.loc[f, "SVO"] for f in FLOCKS], [lab[f] for f in FLOCKS]); panel_letter(ax, "a")
    ax = axs[0, 1]
    for i, c in enumerate(C2.columns):
        v = C2[c].values; xs = i + np.linspace(-0.12, 0.12, len(v))
        dot_col = C_STATE if i >= n_sparse else C_CHANGE
        ax.plot(xs, v, "o", color=dot_col, ms=3.5, alpha=0.85)
        ax.errorbar(i + 0.25, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="s", color="k", ms=4, capsize=2, lw=1)
    if len(C2.columns) > n_sparse:
        ax.axvline(n_sparse - 0.5, color="#888888", ls="--", lw=0.8, zorder=0)
    ax.axhline(0, color="#999999", lw=0.8, zorder=0)
    ax.set_xticks(range(len(C2.columns))); ax.set_xticklabels(C2.columns, rotation=35, ha="right")
    ax.set_ylabel("gain from neighbour turning, $\\Delta R^2$")
    ax.set_title("Gain beyond each comparator (dots: flocks)", loc="left"); ax.margins(y=0.08); panel_letter(ax, "b")
    ax = axs[1, 0]; bl = ["ranks 1–3", "ranks 10–12", "ranks 20–22"]
    for f in FLOCKS: ax.plot(range(3), rk.loc[f, bands].values, "-o", color=C_GREY, lw=0.9, ms=3)
    ax.plot(range(3), rk[bands].mean().values, "-o", color="k", lw=1.8, ms=4, zorder=5)
    ax.axhline(0, color="#999999", lw=0.8, zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(bl); ax.set_xlim(-0.3, 2.7)
    ax.set_ylabel("gain from neighbour turning, $\\Delta R^2$"); ax.margins(y=0.08)
    ax.set_title("Same rows, nearer or farther neighbours", loc="left")
    end_labels(ax, 2.1, [rk.loc[f, "BO_far"] for f in FLOCKS], [lab[f] for f in FLOCKS]); panel_letter(ax, "c")
    ax = axs[1, 1]
    for f in FLOCKS: ax.plot([0, 1], fr.loc[f].values, "-o", color=C_GREY, lw=0.9, ms=3)
    ax.plot([0, 1], fr.mean().values, "-o", color="k", lw=1.8, ms=4, zorder=5)
    ax.axhline(0, color="#999999", lw=0.8, zorder=0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["time forward", "time reversed"]); ax.set_xlim(-0.3, 1.5)
    ax.set_ylabel("gain beyond config. & velocities, $\\Delta R^2$"); ax.margins(y=0.08)
    ax.set_title("Advantage is nearly symmetric in time", loc="left")
    end_labels(ax, 1.06, [fr.loc[f, "reversed"] for f in FLOCKS], [lab[f] for f in FLOCKS]); panel_letter(ax, "d", dx=-0.22)
    fig.savefig(out); plt.close(fig)


SPN = {"jackdaw": "Jackdaws (5 flocks)", "tetra": "Tetras (5 folds of trials)", "human": "People (9 runs)", "locust": "Locusts (4 videos)"}
HEADW = {"jackdaw": 0.4, "tetra": 0.4, "human": 0.4, "locust": 0.8}
SPECIES = ["jackdaw", "tetra", "human", "locust"]


def fig_across_W(D, out, resp="turn", pairs=None, ylab="held-out $\\Delta R^2$ of turning", tables=None):
    Ws = [0.2, 0.4, 0.8, 1.6]
    pairs = pairs or [("SVO", "SV", C_CHANGE, -0.09, "neighbour turning beyond\nconfiguration & velocities", "o"),
                      ("C", "S", C_GREY, 0.09, "rate set minus\nconfiguration set", "s")]
    he = None
    if tables is not None and resp == "turn":
        he_fp = os.path.join(tables, "diag_human_eq1_scale.csv")
        if os.path.isfile(he_fp):
            he = pd.read_csv(he_fp)
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), layout="constrained")
    any_neg = False
    for k, sp in enumerate(SPECIES):
        ax = axs[k]
        ax.axvspan(np.log2(HEADW[sp]) - 0.3, np.log2(HEADW[sp]) + 0.3, color="#E6E6E6", zorder=0, lw=0)
        offscale_vals = []
        for a, b, col, off, lab, mk in pairs:
            ms_ = []
            for W in Ws:
                used_phys = False
                if sp == "human" and he is not None:
                    sub = he[(he.variant == "phys_SV") & (np.isclose(he.W, W)) & (he.contrast == f"{a}-{b}")]
                    if len(sub):
                        row = sub.iloc[0]
                        d = np.array(json.loads(row["per_fold"]), dtype=float)
                        both_neg = (float(row["R2_a_mean"]) < 0) and (float(row["R2_b_mean"]) < 0)
                        used_phys = True
                if not used_phys:
                    g = D[(D.species == sp) & (D.tag == "main") & (D.exp == "grid") & (D.W == W) & (D.resp == resp)]
                    pv = g.pivot_table(index="fold", columns="model", values="R2")
                    d = (pv[a] - pv[b]).dropna().values
                    both_neg = (pv[a].mean() < 0) and (pv[b].mean() < 0)
                x0 = np.log2(W) + off
                if both_neg:
                    any_neg = True
                xs_pts = x0 + rng.uniform(-0.04, 0.04, len(d))
                if sp == "human" and resp == "turn":
                    in_mask = d >= -0.26
                    ax.plot(xs_pts[in_mask], d[in_mask], "o", ms=2.2, color=col, alpha=0.45, mec="none")
                    if (~in_mask).any():
                        ax.plot(xs_pts[~in_mask], np.full((~in_mask).sum(), -0.248), "v", ms=3.2, color=col, alpha=0.85, mec="none", zorder=6)
                        offscale_vals.extend(sorted(d[~in_mask].tolist()))
                else:
                    ax.plot(xs_pts, d, "o", ms=2.2, color=col, alpha=0.45, mec="none")
                ax.errorbar(x0, d.mean(), yerr=d.std(ddof=1) / np.sqrt(len(d)), fmt=mk, color=col,
                            mfc="white" if both_neg else col, mec=col, mew=1.0, ms=4.3 if both_neg else 4,
                            capsize=2, lw=1, zorder=5)
                ms_.append(d.mean())
            ax.plot(np.log2(Ws) + off, ms_, "-", color=col, lw=0.9, zorder=4, label=lab)
        if sp == "human" and resp == "turn":
            ax.set_ylim(-0.26, 0.18)
            if offscale_vals:
                ax.text(np.log2(1.6) - 0.12, -0.245, "2 runs off-scale\n(−0.59, −0.83)", fontsize=5.8,
                        color="#555555", ha="right", va="bottom")
        ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        ax.set_xticks(np.log2(Ws)); ax.set_xticklabels(["0.2", "0.4", "0.8", "1.6"])
        ax.set_xlabel("response window $W$ (s)"); ax.set_title(SPN[sp], loc="left", fontsize=8)
        if not (sp == "human" and resp == "turn"):
            ax.margins(y=0.08)
        if k == 0: ax.set_ylabel(ylab)
        panel_letter(ax, "abcd"[k], dx=-0.2 if k else -0.3)
    handles, labels = axs[0].get_legend_handles_labels()
    if any_neg:
        handles.append(plt.Line2D([], [], marker="o", linestyle="none", mfc="white", mec="#444444", mew=1.0, ms=4.3))
        labels.append("open marker: both models\nmean held-out $R^2<0$")
    fig.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=7)
    fig.savefig(out); plt.close(fig)


VARIANTS = [("main", "main", "Main analysis"), ("j02", "main", "Flock label 02 for 03"), ("rev", "main", "Time-reversed tracks"),
            ("causal", "main", "Past-only scales"), ("inst", "main", "Neighbours needed only at t"),
            ("nofut", "main", "No future-speed condition"), ("w05", "main", "Filter span ×0.5"), ("w2", "main", "Filter span ×2"),
            ("front", "main", "Neighbours ahead only"), ("main", "fixed_lam", "Fixed penalty"),
            ("main", "k1", "One neighbour"), ("main", "k5", "Five neighbours"), ("main", "guard", "Guard gap"),
            ("main", "collective", "Collective turns"), ("main", "onset", "Turn onsets"), ("main", "still", "Still neighbours"),
            ("main", "gbm", "Boosted trees"), ("main", "null", "Time-shift null"),
            ("main", "orig", "Minimal baseline"), ("main", "3d", "3D distances"),
            ("main", "fd", "Finite-difference rates (0.2 s)")]
PAIRS_A = {"gbm": ("PSO", "PS")}
PAIRS_B = {"gbm": ("PC", "PS"), "3d": ("C3", "S3"), "fd": ("C_fd1", "S")}
HEADR = {"jackdaw": 0.4, "tetra": 0.4, "human": 0.4, "locust": 0.8}
MK = {"jackdaw": "o", "tetra": "s", "human": "^", "locust": "D"}
COLS = {"jackdaw": "#111111", "tetra": "#2B5C8A", "human": "#C8641E", "locust": "#7A7A7A"}


def fig4(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 5.6), layout="constrained", sharey=True)
    ys = np.arange(len(VARIANTS))[::-1]
    for k, (pairmap, default, ttl) in enumerate([(PAIRS_A, ("SVO", "SV"), "Turning beyond config. & velocities"),
                                                 (PAIRS_B, ("C", "S"), "Rate set minus configuration set")]):
        ax = axs[k]
        for vi, (tag, exp, name) in enumerate(VARIANTS):
            a, b = pairmap.get(exp, default)
            if k == 0 and exp in ("3d", "fd", "orig"): continue
            for si, sp in enumerate(SPECIES):
                W = HEADR[sp]
                g = D[(D.species == sp) & (D.tag == tag) & (D.exp == exp) & (D.W == W) & (D.resp == "turn")]
                if g.empty: continue
                pv = g.pivot_table(index="fold", columns="model", values="R2")
                if a not in pv or b not in pv: continue
                d = (pv[a] - pv[b]).dropna()
                y = ys[vi] + (1.5 - si) * 0.18
                ax.errorbar(d.mean(), y, xerr=d.std(ddof=1) / np.sqrt(len(d)), fmt=MK[sp], color=COLS[sp], ms=3.5, capsize=1.5, lw=0.9,
                            label=SPN[sp].split(" (")[0] if vi == 0 else None)
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.axhline(2.5, color="#888888", ls="--", lw=0.8, zorder=1)
        if k == 0:
            ax.text(0.5, 1.0, "n/a (C−S only)", transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=7, color="#777777", style="italic")
        for y in ys[::2]: ax.axhspan(y - 0.5, y + 0.5, color="#F3F3F3", zorder=-1, lw=0)
        ax.set_yticks(ys); ax.set_yticklabels([v[2] for v in VARIANTS], fontsize=7)
        ax.set_ylim(-0.6, len(VARIANTS) - 0.4)
        ax.set_xlabel("held-out $\\Delta R^2$ of turning"); ax.set_title(ttl, loc="left", fontsize=8)
        panel_letter(ax, "ab"[k], dx=-0.05 if k else -0.55, dy=1.01)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7, frameon=False)
    fig.savefig(out); plt.close(fig)


def sfig1(cal, out):
    Hs = [calib_mat(cal, "C", "S"), calib_mat(cal, "SHO", "SH"), calib_mat(cal, "BGO", "BG"),
          calib_mat(cal, "BO_near", "B") - calib_mat(cal, "BO_far", "B")]
    ttl = ["Rate set minus configuration set", "Turning beyond state histories", "Turning beyond flock turning",
           "Ranks 1–3 minus ranks 10–12"]
    fig = plt.figure(figsize=(7.2, 6.6))
    pos = [[0.30, 0.59, 0.30, 0.34], [0.635, 0.59, 0.30, 0.34], [0.30, 0.10, 0.30, 0.34], [0.635, 0.10, 0.30, 0.34]]
    for k, (H, t_) in enumerate(zip(Hs, ttl)):
        ax = fig.add_axes(pos[k]); im = heat(ax, H, 0.13)
        ax.set_xticks(range(len(OBS))); ax.set_xticklabels([OL[o] for o in OBS], fontsize=7, rotation=40, ha="right")
        ax.set_yticks(range(len(GENS)))
        if k % 2 == 0:
            ax.set_yticklabels([GSHORT[g] for g in GENS], fontsize=7)
            for t, g in zip(ax.get_yticklabels(), GENS): t.set_color(CLS[GCLS[g]])
        else:
            ax.set_yticklabels([])
        ax.set_title(t_, loc="left", fontsize=8)
        panel_letter(ax, "abcd"[k], dx=-0.78 if k % 2 == 0 else -0.06, dy=1.05)
    cax = fig.add_axes([0.95, 0.30, 0.012, 0.40]); fig.colorbar(im, cax=cax, label="held-out $\\Delta R^2$")
    fig.savefig(out); plt.close(fig)


def sfig2(sim_cache, out):
    plt.rcParams.update({"font.size": 8})
    fig, axs = plt.subplots(3, 6, figsize=(7.2, 4.4), layout="constrained", gridspec_kw=dict(height_ratios=[1.0, 0.8, 0.8]))
    for c_, g in enumerate(GENS):
        z = np.load(os.path.join(sim_cache, f"{g}_0.npz")); P = z["P"][..., :2]; dt_ = float(z["dt"])
        v = np.gradient(P, dt_, axis=0); u = v / np.linalg.norm(v, axis=-1, keepdims=True)
        pol = np.linalg.norm(u.mean(1), axis=-1)
        Psi = np.unwrap(np.arctan2(u.mean(1)[:, 1], u.mean(1)[:, 0]))
        lag = int(round(0.2 / dt_)); Om = np.r_[np.full(lag, np.nan), (Psi[lag:] - Psi[:-lag]) / (lag * dt_)]
        t = np.arange(len(pol)) * dt_; ti = min(len(t) - 1, int(30 / dt_))
        x = P[ti] - P[ti].mean(0); h = u[ti]; col = CLS[GCLS[g]]
        ax = axs[0, c_]; ax.quiver(x[:, 0], x[:, 1], h[:, 0], h[:, 1], color=col, scale=12, width=0.012)
        ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.margins(0.2)
        for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color("#BBBBBB")
        ax.set_title(TSHORT[g], fontsize=7, color=col)
        ax.plot([x[:, 0].min(), x[:, 0].min() + 1.0], [x[:, 1].min() - 0.3] * 2, color="k", lw=1.2)
        axs[1, c_].plot(t, pol, color=col, lw=0.8); axs[1, c_].set_ylim(0, 1.05); axs[1, c_].set_xlim(0, t[-1])
        axs[2, c_].plot(t, Om, color=col, lw=0.6); axs[2, c_].set_ylim(-4.5, 4.5); axs[2, c_].set_xlim(0, t[-1])
        if c_ == 0:
            axs[1, c_].set_ylabel("polarization"); axs[2, c_].set_ylabel("group turning\n(rad s$^{-1}$)")
        else:
            axs[1, c_].set_yticklabels([]); axs[2, c_].set_yticklabels([])
        axs[2, c_].set_xlabel("time (s)")
    panel_letter(axs[0, 0], "a", dx=-0.25); panel_letter(axs[1, 0], "b", dx=-0.6); panel_letter(axs[2, 0], "c", dx=-0.6)
    fig.savefig(out); plt.close(fig)


def sfig3(D, out):
    fig_across_W(D, out, resp="speed", ylab="held-out $\\Delta R^2$ of speed change",
                 pairs=[("SV", "B", C_STATE, -0.09, "configuration & velocities\nbeyond own motion", "s"),
                        ("SVO", "SV", C_CHANGE, 0.09, "neighbour turning beyond\nconfiguration & velocities", "o")])


def main(tables, sim_cache, outdir, which="all"):
    os.makedirs(outdir, exist_ok=True)
    apply_figure_style(sizes=(9, 8, 7))
    D = summarise.load(tables)
    cal = pd.read_csv(os.path.join(tables, "calibration_folds.csv"))
    calr = pd.read_csv(os.path.join(tables, "calibration_folds_rev.csv"))
    jobs = {"Fig1": lambda o: fig1(cal, calr, D, o), "Fig2": lambda o: fig2(D, tables, o), "Fig3": lambda o: fig_across_W(D, o, tables=tables),
            "Fig4": lambda o: fig4(D, o), "SuppFig1": lambda o: sfig1(cal, o), "SuppFig2": lambda o: sfig2(sim_cache, o),
            "SuppFig3": lambda o: sfig3(D, o)}
    for name, fn in jobs.items():
        if which == "all" or name in which.split(","):
            apply_figure_style(sizes=(9, 8, 7)); fn(os.path.join(outdir, name + ".png"))


if __name__ == "__main__":
    main(*sys.argv[1:4], *(sys.argv[4:5] or ["all"]))
