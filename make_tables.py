"""make_tables.py -- LaTeX tables for the manuscript and Supplementary Information.
Usage: python make_tables.py <tables_dir> <tracks_dir_or_recording_totals_csv> <out_dir>
Reads contrasts_all.csv, model_means_all.csv, the score tables, calibration_folds*.csv and
noise_audit.csv. For Table 1, read either generated track arrays or the archived track counts
and durations. Writes table1.tex and si_tab_*.tex into out_dir."""
import sys, os, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summ, summarise

T, TRACKS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
C = pd.read_csv(os.path.join(T, "contrasts_all.csv"), keep_default_na=False, na_values=[""])
D = summarise.load(T)
SP = ["jackdaw", "tetra", "human", "locust"]
SPN = {"jackdaw": "Jackdaw", "tetra": "Tetra", "human": "People", "locust": "Locust"}
HEAD = {"jackdaw": 0.4, "tetra": 0.4, "human": 0.4, "locust": 0.8}

LAB = {  # contrast labels (a, b) -> text
    ("SVO", "SV"): "Neighbour turning beyond configuration and velocities",
    ("SVF", "SV"): "Optic flow beyond configuration and velocities",
    ("SVFO", "SVF"): "Neighbour turning beyond configuration, velocities and optic flow",
    ("C", "S"): "Rate set minus configuration set",
    ("SC", "S"): "Rate set beyond configuration",
    ("SC", "C"): "Configuration beyond rate set",
    ("SV", "B"): "Configuration and velocities beyond own motion",
    ("S", "B"): "Configuration beyond own motion",
    ("SV", "S"): "Velocity terms beyond configuration",
    ("BO", "B"): "Neighbour turning beyond own motion",
    ("BF", "B"): "Optic flow beyond own motion",
    ("SHO", "SH"): "Neighbour turning beyond own and neighbour state histories",
    ("SVHSO", "SVHS"): "Neighbour turning beyond histories and velocity terms",
    ("SVHO", "SVH"): "Neighbour turning beyond own history and velocity terms",
    ("BH", "B"): "Own turning history beyond own motion",
    ("BMS", "B"): "Multi-scale own turning beyond own motion",
    ("BMSO", "BMS"): "Neighbour turning beyond multi-scale own turning",
    ("SF", "S"): "Forecast configuration beyond configuration",
    ("SFO", "SF"): "Neighbour turning beyond forecast configuration",
    ("SVO", "SF"): "Configuration, velocities and turning beyond forecast configuration",
    ("EGO", "B"): "Body-frame rates beyond own motion",
    ("SEGO", "S"): "Body-frame rates beyond configuration",
    ("SH", "B"): "State histories beyond own motion",
    ("BGO", "BG"): "Neighbour turning beyond flock turning",
    ("BG", "B"): "Flock turning beyond own motion",
    ("SVGO", "SVG"): "Neighbour turning beyond flock turning, configuration and velocities",
    ("BGLO", "BGL"): "Neighbour turning beyond turning of ranks 4--9",
    ("BGL", "B"): "Turning of ranks 4--9 beyond own motion",
    ("BOf", "B"): "Turning of neighbours ahead beyond own motion",
    ("BOb", "B"): "Turning of neighbours behind beyond own motion",
    ("BOfb", "BOf"): "Turning of neighbours behind beyond those ahead",
    ("BO_near", "B"): "Turning of ranks 1--3 beyond own motion (matched rows)",
    ("BO_mid", "B"): "Turning of ranks 10--12 beyond own motion (matched rows)",
    ("BO_far", "B"): "Turning of the far band beyond own motion (matched rows)",
    ("BO_far_near", "BO_far"): "Turning of ranks 1--3 beyond the far band",
    ("SVO_near", "SV_near"): "Ranks 1--3: turning beyond configuration and velocities",
    ("SVO_mid", "SV_mid"): "Ranks 10--12: turning beyond configuration and velocities",
    ("SVO_far", "SV_far"): "Far band: turning beyond configuration and velocities",
    ("C_near", "S_near"): "Ranks 1--3: rate set minus configuration set",
    ("C_mid", "S_mid"): "Ranks 10--12: rate set minus configuration set",
    ("C_far", "S_far"): "Far band: rate set minus configuration set",
    ("SV_near", "B"): "Ranks 1--3: configuration and velocities beyond own motion",
    ("SV_far", "B"): "Far band: configuration and velocities beyond own motion",
    ("SV_far_near", "SV_far"): "Configuration and velocities of ranks 1--3 beyond far band",
    ("BO_r1", "B"): "Turning of the nearest neighbour beyond own motion",
    ("BO_r2", "B"): "Turning of the second neighbour beyond own motion",
    ("BO_r3", "B"): "Turning of the third neighbour beyond own motion",
    ("C3", "S3"): "Rate set minus configuration set, 3D distances",
    ("SC3", "S3"): "Rate set beyond configuration, 3D distances",
    ("C_fd0", "S"): "Finite-difference rates (0.1 s) minus configuration",
    ("C_fd1", "S"): "Finite-difference rates (0.2 s) minus configuration",
    ("C_fd2", "S"): "Finite-difference rates (0.4 s) minus configuration",
    ("SC_fd0", "S"): "Finite-difference rates (0.1 s) beyond configuration",
    ("SC_fd1", "S"): "Finite-difference rates (0.2 s) beyond configuration",
    ("SC_fd2", "S"): "Finite-difference rates (0.4 s) beyond configuration",
    ("PSO", "PS"): "Trees: turning primitives beyond configuration primitives",
    ("PSF", "PS"): "Trees: optic-flow primitives beyond configuration primitives",
    ("PSFO", "PSF"): "Trees: turning beyond configuration and optic flow",
    ("PSFO", "PSO"): "Trees: optic flow beyond configuration and turning",
    ("PS", "PB"): "Trees: configuration primitives beyond own motion",
    ("PC", "PS"): "Trees: rate primitives minus configuration primitives",
    ("C", "B"): "Rate set beyond own motion",
    ("SVO", "B"): "Configuration, velocities and turning beyond own motion",
}
EXPN = {"main": "Main", "hist": "History", "group": "Flock turning", "group_local": "Local group turning",
        "front": "Ahead and behind", "ranks": "Ranks", "ranks_nearfar": "Near given far", "single": "Single neighbours",
        "collective": "Collective turns", "onset": "Turn onsets", "still": "Still neighbours", "crawl": "Crawling",
        "null": "Time-shift null", "guard": "Guard gap", "3d": "3D distances", "fd": "Finite differences",
        "k1": "One neighbour", "k5": "Five neighbours", "gbm": "Boosted trees", "orig": "Minimal baseline, fixed penalty",
        "orig_nested": "Minimal baseline, nested penalty", "fixed_lam": "Fixed penalty"}


def f4(x):
    return "--" if not np.isfinite(x) else (f"${x:.4f}$" if x >= 0 else f"$-{abs(x):.4f}$")


def pv(x):
    return "--" if not np.isfinite(x) else (f"{x:.4f}" if x >= 0.0001 else f"{x:.1e}")


def exact_rows(sp, tag, exp, W, a, b, resp="turn"):
    g = D[(D.species == sp) & (D.tag == tag) & (D.exp == exp) & (D.W == W) & (D.resp == resp)]
    if g.empty:
        return np.nan
    ga = g[g.model == a].drop_duplicates("fold")
    gb = g[g.model == b].drop_duplicates("fold")
    common_folds = set(ga.fold).intersection(set(gb.fold))
    ga = ga[ga.fold.isin(common_folds)]
    return int(ga.n_test.sum()) if len(ga) else np.nan


def ncom(sp, tag, exp, W, resp="turn"):
    g = D[(D.species == sp) & (D.tag == tag) & (D.exp == exp) & (D.W == W) & (D.resp == resp)]
    if g.empty:
        return np.nan
    m = g.drop_duplicates(["fold", "model"]).groupby("model").n_test.sum().max()
    return int(m) if pd.notna(m) else np.nan


def crow(r, label=None, extra=None):
    lab = label or LAB.get((r.a, r.b), f"{r.a} $-$ {r.b}")
    cells = [lab] + ([extra] if extra is not None else []) + [f4(r["mean"]), f4(r["sem"]), f"{int(r.n_pos)}/{int(r.n)}", pv(r.p_signflip),
                                                            f4(r["min"]), f4(r["max"])]
    return " & ".join(cells) + r" \\"


def contrast_table(fn, rows_spec, caption, label, note_rows=True):
    """rows_spec: list of (species, tag, exp, W, a, b, group_label)."""
    lines = [r"\begin{longtable}{@{}p{6.5cm}rrrrrrr@{}}", r"\caption{" + caption + r"}\label{" + label + r"}\\",
             r"\toprule", r"Contrast & Rows & Mean & s.e.m. & Pos. & $P$ & Min & Max \\", r"\midrule", r"\endfirsthead",
             r"\toprule", r"Contrast & Rows & Mean & s.e.m. & Pos. & $P$ & Min & Max \\", r"\midrule", r"\endhead",
             r"\bottomrule", r"\endfoot"]
    cur = None
    for sp, tag, exp, W, a, b, grp in rows_spec:
        g = C[(C.species == sp) & (C.tag == tag) & (C.exp == exp) & (C.W == W) & (C.a == a) & (C.b == b) & (C.resp == "turn")]
        if g.empty: continue
        if grp != cur:
            lines.append(r"\multicolumn{8}{@{}l}{\emph{" + grp + r"}}\\"); cur = grp
        n = exact_rows(sp, tag, exp, W, a, b)
        lines.append(crow(g.iloc[0], extra=f"{n:,}" if np.isfinite(n) else "--"))
    lines.append(r"\end{longtable}")
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table 1
NA = pd.read_csv(os.path.join(T, "noise_audit.csv"))
NA = NA[~((NA.dataset == "jackdaw") & NA.file.str.contains("flock02|DataS2"))]
FILT = {"jackdaw": 0.15, "tetra": 0.2, "locust": 0.4, "human": 1.0}
SET = {"jackdaw": "Wild flocks, 3D reconstruction", "tetra": "Ring-shaped tank, groups of 4--10",
       "locust": "Wild bands, overhead video", "human": "5-m corridor, nine densities"}
UNIT = {"jackdaw": "m", "tetra": "mm", "locust": "cm", "human": "m"}
PAT = {"jackdaw": "jackdaw/DataS1_flock0[13456].npz", "tetra": "tetra/exp*.npz", "locust": "locust/*.npz",
       "human": "human/traj_UNI_CORR_500_*.npz"}
REC = {"jackdaw": "5 flocks", "tetra": "43 trials (5 folds)", "locust": "27 clips (4 videos)", "human": "9 runs"}
archived_totals = None
if os.path.isfile(TRACKS):
    archived_totals = pd.read_csv(TRACKS).set_index("species")
    if not archived_totals.index.is_unique or set(archived_totals.index) != set(SP):
        raise ValueError("Expected one recording-total row for each species")
t1 = [r"\begin{tabular}{@{}lrlrrrrrrrr@{}}", r"\toprule",
      r"Species & Rate & Recordings & Tracks & Duration & Filter & Median & $\sigma$/NND & $\sigma/(s\,w)$ & $\rho_1$ & Rows \\",
      r" & (Hz) & & & (min) & (s) & NND & (\%) & (\%) & & \\", r"\midrule"]
for sp in SP:
    if archived_totals is not None:
        ntr = int(archived_totals.loc[sp, "tracks"])
        duration_min = float(archived_totals.loc[sp, "duration_min"])
    else:
        files = sorted(glob.glob(os.path.join(TRACKS, PAT[sp])))
        if not files:
            raise ValueError(f"Table 1 requires track files for {sp}: {TRACKS}")
        ntr = 0
        duration = 0.0
        for f in files:
            with np.load(f) as z:
                frames, tracks, _ = z["P"].shape
                ntr += tracks
                duration += frames * float(z["dt"])
        duration_min = duration / 60
    a = NA[NA.dataset == sp]
    rate = int(round(1 / a.dt.median()))
    w_act = float(a.filter_s.median())
    s_nnd = a.sigma_over_nnd * 100; s_sw = a.sigma_over_sw * 100
    rows = exact_rows(sp, "main", "main", HEAD[sp], "SVO", "SV")
    t1.append(" & ".join([SPN[sp], str(rate), REC[sp], f"{ntr:,}", f"{duration_min:,.1f}", f"{w_act:.2f}",
                          f"{a.nnd.median():.{2 if sp != 'tetra' else 1}f} {UNIT[sp]}",
                          f"{s_nnd.median():.2f} [{s_nnd.min():.2f}--{s_nnd.max():.2f}]",
                          f"{s_sw.median():.2f}", f"${a.d2_lag1.median():.2f}$".replace("$-", "$-"),
                          f"{rows:,}" if np.isfinite(rows) else "--"]) + r" \\")
t1 += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "table1.tex"), "w").write("\n".join(t1) + "\n")

# ---------------------------------------------------------------- S2 frames
fr = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
      r"Species & Frame (s) & \multicolumn{4}{c}{Response: frames (centre offset, s) for $W=$ 0.2, 0.4, 0.8, 1.6 s} & History lags (frames) \\",
      r"\midrule"]
for sp in SP:
    dt = float(NA[NA.dataset == sp].dt.median())
    cells = []
    for W in [0.2, 0.4, 0.8, 1.6]:
        n = max(5, int(round(W / dt))); cells.append(f"{n} ({(1 + n // 2) * dt:.3f})")
    taus = [max(1, int(round(x / dt))) for x in [0.1, 0.2, 0.4]]
    fr.append(" & ".join([SPN[sp], f"{dt:.4f}"] + cells + [", ".join(map(str, taus))]) + r" \\")
fr += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "si_tab_frames.tex"), "w").write("\n".join(fr) + "\n")

# ---------------------------------------------------------------- S3 calibration
cal = pd.read_csv(os.path.join(T, "calibration_folds.csv"))
calr = pd.read_csv(os.path.join(T, "calibration_folds_rev.csv"))
GENS = ["state", "state_delay", "state_dist", "common", "change", "copy"]
GL = {"state": "Zonal state rule", "state_delay": "Delayed alignment + turns", "state_dist": "Distance-weighted alignment + turns",
      "common": "No interaction, shared wave", "change": "Rate rule", "copy": "Turn copying + weak alignment"}
OBS = ["none", "white_1x", "white_2x", "white_4x", "grid", "corr_grid", "none_rev", "grid_rev"]
OL = {"none": "none", "white_1x": "white $\\times$1", "white_2x": "white $\\times$2", "white_4x": "white $\\times$4",
      "grid": "grid", "corr_grid": "smoothed + grid", "none_rev": "none, reversed", "grid_rev": "grid, reversed"}
allc = pd.concat([cal, calr])
CP = [("SVO", "SV"), ("SVF", "SV"), ("C", "S"), ("SHO", "SH"), ("BGO", "BG"), ("BO_near", "B"), ("BO_far", "B")]
for W in [0.4, 0.8]:
    hdr = r"Observation & SVO$-$SV (s.e.m.) & SVF$-$SV & C$-$S & SHO$-$SH & BGO$-$BG & Ranks 1--3 & Ranks 10--12 \\"
    L = [r"\begin{longtable}{@{}lrrrrrrr@{}}",
         r"\caption{\textbf{Calibration on simulated groups, $W=" + f"{W}" + r"$~s.} Mean held-out $\Delta R^2$ across five whole runs (s.e.m.\ in brackets for the first contrast). Columns: neighbour turning beyond configuration and velocities (SVO$-$SV); optic flow beyond configuration and velocities (SVF$-$SV); rate set minus configuration set (C$-$S); neighbour turning beyond own and neighbour state histories (SHO$-$SH); neighbour turning beyond the mean turning of the other agents except the three nearest (BGO$-$BG); turning of ranks 1--3 and of ranks 10--12 beyond own motion. Observation models are defined in Supplementary Note~1.}\label{tab:calib" + ("" if W == 0.4 else "08") + r"}\\",
         r"\toprule", hdr, r"\midrule", r"\endfirsthead", r"\toprule", hdr, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for gname in GENS:
        L.append(r"\multicolumn{8}{@{}l}{\emph{" + GL[gname] + r"}}\\")
        for ob in OBS:
            g = allc[(allc.gen == gname) & (allc.obs == ob) & (allc.W == W)]
            if g.empty: continue
            cells = []
            p = g.pivot_table(index="fold", columns="model", values="R2")
            for a, b in CP:
                if a in p and b in p:
                    dd = (p[a] - p[b]).dropna()
                    s = f"{dd.mean():.4f}" + (f" ({dd.std(ddof=1) / np.sqrt(len(dd)):.4f})" if (a, b) == ("SVO", "SV") else "")
                    cells.append(s.replace("-", "$-$"))
                else:
                    cells.append("--")
            L.append(" & ".join([OL[ob]] + cells) + r" \\")
        L.append(r"\addlinespace")
    L.append(r"\end{longtable}")
    open(os.path.join(OUT, f"si_tab_calib{'' if W == 0.4 else '08'}.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S4 nested models per W (all species)
MM = ["B", "S", "SV", "SVO", "SVF", "C", "SC"]
L = [r"\begin{longtable}{@{}llrrrrrrrrr@{}}",
     r"\caption{\textbf{Held-out $R^2$ of turning for nested models across response windows.} Means across held-out recordings. B, own motion; S, plus configuration; SV, plus velocity terms; SVO, plus neighbour turning; SVF, plus optic flow; C, own motion plus rates (optic flow and neighbour turning); SC, configuration and rates. $\Delta_\Omega$, mean paired gain SVO$-$SV with the number of positive recordings.}\label{tab:nested}\\",
     r"\toprule", r"Species & $W$ (s) & Rows & B & S & SV & SVO & SVF & C & SC & $\Delta_\Omega$ (pos.) \\", r"\midrule", r"\endfirsthead",
     r"\toprule", r"Species & $W$ (s) & Rows & B & S & SV & SVO & SVF & C & SC & $\Delta_\Omega$ (pos.) \\", r"\midrule", r"\endhead",
     r"\bottomrule", r"\endfoot"]
M = pd.read_csv(os.path.join(T, "model_means_all.csv"), keep_default_na=False, na_values=[""])
for sp in SP:
    for W in [0.2, 0.4, 0.8, 1.6]:
        g = M[(M.species == sp) & (M.tag == "main") & (M.exp == "grid") & (M.W == W) & (M.resp == "turn")].set_index("model")
        if g.empty: continue
        c = C[(C.species == sp) & (C.tag == "main") & (C.exp == "grid") & (C.W == W) & (C.resp == "turn") & (C.a == "SVO") & (C.b == "SV")]
        dO = f"{f4(c.iloc[0]['mean'])} ({int(c.iloc[0].n_pos)}/{int(c.iloc[0].n)})" if len(c) else "--"
        L.append(" & ".join([SPN[sp], f"{W}", f"{ncom(sp, 'main', 'grid', W):,}"] + [f4(g.loc[m, "mean"]) if m in g.index else "--" for m in MM] + [dO]) + r" \\")
    L.append(r"\addlinespace")
L.append(r"\end{longtable}")
open(os.path.join(OUT, "si_tab_nested.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S5 speed
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Species & $W$ (s) & B & SV$-$B & SVO$-$SV & C$-$S & SC$-$S \\", r"\midrule"]
for sp in SP:
    for W in [0.2, 0.4, 0.8, 1.6]:
        g = M[(M.species == sp) & (M.tag == "main") & (M.exp == "grid") & (M.W == W) & (M.resp == "speed")].set_index("model")
        if g.empty: continue
        cs = []
        for a, b in [("SV", "B"), ("SVO", "SV"), ("C", "S"), ("SC", "S")]:
            c = C[(C.species == sp) & (C.tag == "main") & (C.exp == "grid") & (C.W == W) & (C.resp == "speed") & (C.a == a) & (C.b == b)]
            cs.append(f4(c.iloc[0]["mean"]) if len(c) else "--")
        L.append(" & ".join([SPN[sp], f"{W}", f4(g.loc["B", "mean"])] + cs) + r" \\")
    L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "si_tab_speed.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S6-S10 controls per species
def spec(sp, W, tag="main"):
    rs = []
    order = [("main", [("SVO", "SV"), ("SVF", "SV"), ("SVFO", "SVF"), ("C", "S"), ("SC", "S"), ("SC", "C"), ("SV", "B"), ("S", "B"), ("BO", "B"), ("BF", "B")]),
             ("hist", [("SHO", "SH"), ("SVHSO", "SVHS"), ("SVHO", "SVH"), ("BH", "B"), ("BMS", "B"), ("BMSO", "BMS"), ("SF", "S"), ("SFO", "SF"), ("EGO", "B"), ("SEGO", "S")]),
             ("group", [("BG", "B"), ("BGO", "BG"), ("SVGO", "SVG")]), ("group_local", [("BGL", "B"), ("BGLO", "BGL")]),
             ("front", [("BOf", "B"), ("BOb", "B"), ("BOfb", "BOf")]),
             ("ranks", [("BO_near", "B"), ("BO_mid", "B"), ("BO_far", "B"), ("BO_far_near", "BO_far"), ("SVO_near", "SV_near"), ("SVO_mid", "SV_mid"), ("SVO_far", "SV_far"), ("C_near", "S_near"), ("C_far", "S_far")]),
             ("ranks_nearfar", [("BO_far", "B"), ("BO_far_near", "BO_far")]),
             ("single", [("BO_r1", "B"), ("BO_r2", "B"), ("BO_r3", "B")]),
             ("collective", [("SVO", "SV"), ("C", "S")]), ("onset", [("SVO", "SV"), ("C", "S")]), ("still", [("SVO", "SV"), ("C", "S")]),
             ("crawl", [("SVO", "SV"), ("C", "S")]), ("guard", [("SVO", "SV"), ("C", "S")]), ("null", [("SVO", "SV"), ("C", "S"), ("SV", "B")]),
             ("gbm", [("PSO", "PS"), ("PSF", "PS"), ("PSFO", "PSF"), ("PS", "PB"), ("PC", "PS")]),
             ("3d", [("C3", "S3"), ("SC3", "S3")]), ("fd", [("C_fd0", "S"), ("C_fd1", "S"), ("C_fd2", "S")]),
             ("k1", [("SVO", "SV"), ("C", "S")]), ("k5", [("SVO", "SV"), ("C", "S")]),
             ("orig", [("C", "S")]), ("orig_nested", [("C", "S")]), ("fixed_lam", [("SVO", "SV"), ("C", "S")])]
    for exp, pairs in order:
        if sp == "tetra" and exp == "ranks_nearfar":
            continue
        for a, b in pairs:
            rs.append((sp, tag, exp, W, a, b, EXPN[exp]))
    return rs


CAPS = {"jackdaw": "Jackdaw analyses at $W=0.4$~s", "tetra": "Tetra analyses at $W=0.4$~s",
        "human": "Pedestrian analyses at $W=0.4$~s", "locust": "Locust analyses at $W=0.8$~s"}
BASE_CAP = (r" Contrasts are paired differences in held-out $R^2$ across held-out recordings: mean, s.e.m., number positive out of the number of recordings, exact two-sided sign-flip $P$, and the smallest and largest recording. Rows: focal time points actually scored across held-out test folds on identical rows for all models of the comparison.")
FAR_OTHER = r" The far band is ranks 20--22 in the rank analysis and ranks 10--12 in the near-given-far analysis."
FAR_TETRA = r" The far band is ranks 5--7 (groups of 8 and 10)."
for sp, lab in [("jackdaw", "tab:jd"), ("tetra", "tab:tetra"), ("human", "tab:human"), ("locust", "tab:locust")]:
    far_txt = FAR_TETRA if sp == "tetra" else FAR_OTHER
    contrast_table(f"si_tab_{sp}.tex", spec(sp, HEAD[sp]), r"\textbf{" + CAPS[sp] + r".}" + BASE_CAP + far_txt, lab)
contrast_table("si_tab_human16.tex", spec("human", 1.6), r"\textbf{Pedestrian analyses at $W=1.6$~s.}" + BASE_CAP + FAR_OTHER, "tab:human16")
contrast_table("si_tab_humanfront.tex",
               [("human", "front", "main", W, a, b, f"Neighbours ahead only, $W={W}$~s") for W in [0.4, 1.6] for a, b in
                [("SVO", "SV"), ("SVF", "SV"), ("C", "S"), ("SV", "B"), ("BO", "B")]],
               r"\textbf{Pedestrians, with neighbours restricted to those ahead.}" + BASE_CAP, "tab:humanfront")

# ---------------------------------------------------------------- S11 robustness across species
VAR21 = [
    ("main", "main", "Main analysis", ("SVO", "SV"), ("C", "S")),
    ("j02", "main", "Flock label 02 for 03", ("SVO", "SV"), ("C", "S")),
    ("rev", "main", "Time-reversed tracks", ("SVO", "SV"), ("C", "S")),
    ("causal", "main", "Past-only scales", ("SVO", "SV"), ("C", "S")),
    ("inst", "main", "Neighbours needed only at $t$", ("SVO", "SV"), ("C", "S")),
    ("nofut", "main", "No future-speed condition", ("SVO", "SV"), ("C", "S")),
    ("w05", "main", "Filter span $\\times0.5$", ("SVO", "SV"), ("C", "S")),
    ("w2", "main", "Filter span $\\times2$", ("SVO", "SV"), ("C", "S")),
    ("front", "main", "Neighbours ahead only", ("SVO", "SV"), ("C", "S")),
    ("main", "fixed_lam", "Fixed penalty", ("SVO", "SV"), ("C", "S")),
    ("main", "orig", "Minimal baseline", None, ("C", "S")),
    ("main", "k1", "One neighbour", ("SVO", "SV"), ("C", "S")),
    ("main", "k5", "Five neighbours", ("SVO", "SV"), ("C", "S")),
    ("main", "3d", "3D distances", None, ("C3", "S3")),
    ("main", "fd", "Finite-difference rates (0.2~s)", None, ("C_fd1", "S")),
    ("main", "guard", "Guard gap", ("SVO", "SV"), ("C", "S")),
    ("main", "collective", "Collective turns", ("SVO", "SV"), ("C", "S")),
    ("main", "onset", "Turn onsets", ("SVO", "SV"), ("C", "S")),
    ("main", "still", "Still neighbours", ("SVO", "SV"), ("C", "S")),
    ("main", "gbm", "Boosted trees", ("PSO", "PS"), ("PC", "PS")),
    ("main", "null", "Time-shift null", ("SVO", "SV"), ("C", "S")),
]
L = [r"\begin{longtable}{@{}llrrrr@{}}",
     r"\caption{\textbf{Robustness of the forecasting gains across species.} Neighbour turning beyond configuration and velocities ($\Delta_\Omega$; SVO$-$SV for ridge models, turning beyond configuration primitives for boosted trees) and the rate set minus the configuration set (C$-$S; rate minus configuration primitives for boosted trees) across all 21 analysis variants shown in Fig.~4, evaluated at each species' headline window (jackdaws, tetras and people 0.4~s; locusts 0.8~s): mean $\pm$ s.e.m.\ across held-out recordings and number positive. Dashes indicate contrasts not defined for a given variant.}\label{tab:robust}\\",
     r"\toprule", r"Variant & Species & $\Delta_\Omega$ & pos. & C$-$S & pos. \\", r"\midrule", r"\endfirsthead",
     r"\toprule", r"Variant & Species & $\Delta_\Omega$ & pos. & C$-$S & pos. \\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
for tag, exp, name, pa, pb in VAR21:
    first = True
    for sp in SP:
        cells = []
        for pair in (pa, pb):
            if pair is None:
                cells += ["--", "--"]
            else:
                a, b = pair
                c = C[(C.species == sp) & (C.tag == tag) & (C.exp == exp) & (C.W == HEAD[sp]) & (C.resp == "turn") & (C.a == a) & (C.b == b)]
                if len(c):
                    r = c.iloc[0]; cells += [f"{f4(r['mean'])} $\\pm$ {f4(r['sem'])}", f"{int(r.n_pos)}/{int(r.n)}"]
                else:
                    cells += ["--", "--"]
        if all(x == "--" for x in cells): continue
        L.append(" & ".join([name if first else "", SPN[sp]] + cells) + r" \\"); first = False
    L.append(r"\addlinespace")
L.append(r"\end{longtable}")
open(os.path.join(OUT, "si_tab_robust.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S12 pooled R2
P = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in glob.glob(os.path.join(T, "pooled_*_main_*.csv"))])
L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"Species & $W$ (s) & B & SV & SVO & SVO$-$SV (pooled) & SVO$-$SV (fold mean) & C$-$S (pooled) \\", r"\midrule"]
for sp in SP:
    for W in [0.2, 0.4, 0.8, 1.6]:
        g = P[(P.species == sp) & (P.tag == "main") & (P.exp == "grid") & (P.W == W) & (P.resp == "turn")].drop_duplicates("model").set_index("model")
        if g.empty: continue
        c = C[(C.species == sp) & (C.tag == "main") & (C.exp == "grid") & (C.W == W) & (C.resp == "turn") & (C.a == "SVO") & (C.b == "SV")]
        L.append(" & ".join([SPN[sp], f"{W}", f4(g.loc["B", "R2_pooled"]), f4(g.loc["SV", "R2_pooled"]), f4(g.loc["SVO", "R2_pooled"]),
                             f4(g.loc["SVO", "R2_pooled"] - g.loc["SV", "R2_pooled"]), f4(c.iloc[0]["mean"]) if len(c) else "--",
                             f4(g.loc["C", "R2_pooled"] - g.loc["S", "R2_pooled"])]) + r" \\")
    L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "si_tab_pooled.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S13 weights and per-flock values (jackdaw)
g = D[(D.species == "jackdaw") & (D.tag == "main") & (D.exp == "main") & (D.model == "SVO")].sort_values("fold")
L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
     r"Held-out flock & Test rows & $\lambda$ & $w_1$ & $w_2$ & $w_3$ & $R^2_{\mathrm{SV}}$ & $R^2_{\mathrm{SVO}}$ & $\Delta_\Omega$ \\", r"\midrule"]
sv = D[(D.species == "jackdaw") & (D.tag == "main") & (D.exp == "main") & (D.model == "SV")].set_index("fold").R2
for _, r in g.iterrows():
    w = json.loads(r.coef)
    L.append(" & ".join([r.fold_label.replace("DataS1_flock", "Flock "), f"{int(r.n_test):,}", f"{r.lam:g}"] + [f"{x:.4f}" for x in w] +
                        [f"{sv[r.fold]:.4f}", f"{r.R2:.4f}", f"{r.R2 - sv[r.fold]:.4f}"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "si_tab_weights.tex"), "w").write("\n".join(L) + "\n")

# per-flock values of key jackdaw contrasts
KEY = [("main", "main", "SVO", "SV", "Turning beyond configuration and velocities"), ("main", "main", "C", "S", "Rate set minus configuration set"),
       ("main", "hist", "SHO", "SH", "Turning beyond state histories"), ("main", "group", "BGO", "BG", "Turning beyond flock turning"),
       ("main", "ranks_nearfar", "BO_far_near", "BO_far", "Ranks 1--3 beyond ranks 10--12"), ("main", "hist", "SFO", "SF", "Turning beyond forecast configuration"),
       ("main", "gbm", "PSO", "PS", "Trees: turning beyond configuration"), ("rev", "main", "SVO", "SV", "Time reversed: turning beyond configuration and velocities"),
       ("j02", "main", "SVO", "SV", "Label 02 for 03: turning beyond configuration and velocities")]
L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"Contrast & Flock 01 & Flock 03 & Flock 04 & Flock 05 & Flock 06 \\", r"\midrule"]
for tag, exp, a, b, name in KEY:
    g = D[(D.species == "jackdaw") & (D.tag == tag) & (D.exp == exp) & (D.W == 0.4) & (D.resp == "turn")]
    p = g.pivot_table(index="fold", columns="model", values="R2")
    if a not in p or b not in p: continue
    d = (p[a] - p[b]).values
    L.append(" & ".join([name] + [f4(x) for x in d]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "si_tab_perflock.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- S17 jackdaw dense history & joint local background
dj_csv = os.path.join(T, "jackdaw_dense_joint_results.csv")
if os.path.isfile(dj_csv):
    dj = pd.read_csv(dj_csv)
    def dj_row(label_csv, contrast_csv, display_name):
        r = dj[(dj.label == label_csv) & (dj.contrast == contrast_csv)].iloc[0]
        return f"{display_name} & {int(r.rows):,} & {f4(r['mean'])} & {f4(r['sem'])} & {int(r.n_pos)}/{int(r.n)} & {pv(r.p_signflip)} & {f4(r['min'])} & {f4(r['max'])} \\\\"
    L17 = [
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{6.6cm}rrrrrrr@{}}",
        r"\caption{\textbf{Jackdaw dense frame-by-frame history, causal local-background joint controls and leave-out-Flock-04 refits ($W=0.4$~s).} Models within each block are fitted and scored on identical rows requiring continuous 24-frame (0.4~s) past tracking of the focal bird and its three nearest neighbours and at least 12 eligible neighbours (except the first two rows, which refit the main SVO$-$SV analysis with Flock~04 excluded from both training and test). SparseH, current SV plus lags at 0.1, 0.2 and 0.4~s; DenseH9 and DenseH24, current SV plus every frame over the past 0.15~s (9 frames, matching the causal filter span) or 0.4~s (24 frames); BG, causal local (ranks 4--9) and flock (all others) mean turning at $t$ and lags 0.1, 0.2 and 0.4~s (BG0 uses $t$ only); Near, turning of ranks 1--3; Far, turning of ranks 10--12. Exact two-sided sign-flip $P$ values are shown to four decimal places; absolute held-out $R^2$ values and inner-CV penalties $\lambda$ for each model are listed in Supplementary Table~19b.}\label{tab:densejoint}\\",
        r"\toprule", r"Contrast & Rows & Mean & s.e.m. & Pos. & $P$ & Min & Max \\", r"\midrule", r"\endfirsthead",
        r"\toprule", r"Contrast & Rows & Mean & s.e.m. & Pos. & $P$ & Min & Max \\", r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
        r"\multicolumn{8}{@{}l}{\emph{Main analysis refitted without Flock 04 (4 flocks)}}\\ ",
        dj_row("Main_no04_full", "Main_SVO-SV", "Main SVO$-$SV without Flock 04 (flocks 01, 03, 05, 06)"),
        dj_row("Alt02_no04_full", "Main_SVO-SV", "Alt-02 SVO$-$SV without Flock 04 (flocks 01, 02, 05, 06)"),
        r"\multicolumn{8}{@{}l}{\emph{Five flocks (01, 03--06), matched joint rows}}\\ ",
        dj_row("Main_std", "SVO-SV", "Near beyond current configuration and velocities (SVO$-$SV)"),
        dj_row("Main_std", "SparseH+Near-SparseH", "Near beyond sparse 3-lag history and velocities"),
        dj_row("Main_std", "SparseH+BG0+Near-SparseH+BG0", "Near beyond sparse 3-lag history and causal BG0"),
        dj_row("Main_std", "DenseH9+Near-DenseH9", "Near beyond dense 9-frame (0.15~s) history"),
        dj_row("Main_std", "DenseH+Near-DenseH", "Near beyond dense 24-frame (0.4~s) history"),
        dj_row("Main_std", "DenseH+Far-DenseH", "Far (ranks 10--12) beyond dense 24-frame history"),
        dj_row("Main_std", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and causal BG"),
        dj_row("Main_std", "DenseH+BG+Far-DenseH+BG", "Far beyond dense 24-frame history and causal BG"),
        dj_row("Main_std", "DenseH+BG+Far+Near-DenseH+BG+Far", "Near beyond dense 24-frame history, causal BG and Far"),
        r"\multicolumn{8}{@{}l}{\emph{Five flocks (01, 03--06), strict per-inner-fold preprocessing}}\\ ",
        dj_row("Main_std_strict", "DenseH+Near-DenseH", "Near beyond dense 24-frame history (strict inner CV)"),
        dj_row("Main_std_strict", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and BG (strict inner CV)"),
        dj_row("Main_causal_strict", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and BG (past-only scales, strict)"),
        r"\multicolumn{8}{@{}l}{\emph{Label 02 for 03 (01, 02, 04--06), matched joint rows}}\\ ",
        dj_row("Alt02_std", "DenseH+Near-DenseH", "Near beyond dense 24-frame history (label 02)"),
        dj_row("Alt02_std", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and causal BG (label 02)"),
        dj_row("Alt02_causal_strict", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and BG (label 02, past-only, strict)"),
        r"\multicolumn{8}{@{}l}{\emph{Refitted without Flock 04 (01, 03, 05, 06), matched joint rows}}\\ ",
        dj_row("No04_03_std", "SVO-SV", "Near beyond current configuration and velocities"),
        dj_row("No04_03_std", "SparseH+Near-SparseH", "Near beyond sparse 3-lag history and velocities"),
        dj_row("No04_03_std", "DenseH9+Near-DenseH9", "Near beyond dense 9-frame (0.15~s) history"),
        dj_row("No04_03_std", "DenseH+Near-DenseH", "Near beyond dense 24-frame history"),
        dj_row("No04_03_std", "DenseH+Far-DenseH", "Far (ranks 10--12) beyond dense 24-frame history"),
        dj_row("No04_03_std", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and causal BG"),
        dj_row("No04_03_std", "DenseH+BG+Far-DenseH+BG", "Far beyond dense 24-frame history and causal BG"),
        dj_row("No04_03_std", "DenseH+BG+Far+Near-DenseH+BG+Far", "Near beyond dense 24-frame history, causal BG and Far"),
        r"\multicolumn{8}{@{}l}{\emph{Refitted without Flock 04, label 02 for 03 (01, 02, 05, 06)}}\\ ",
        dj_row("No04_02_std", "DenseH+Near-DenseH", "Near beyond dense 24-frame history (label 02, no Flock 04)"),
        dj_row("No04_02_std", "DenseH+BG+Near-DenseH+BG", "Near beyond dense 24-frame history and BG (label 02, no Flock 04)"),
        r"\end{longtable}",
    ]
    open(os.path.join(OUT, "si_tab_densejoint.tex"), "w", encoding="utf-8").write("\n".join(L17) + "\n")

# ---------------------------------------------------------------- S18 simulated dense-history calibration
sd_csv = os.path.join(T, "diag_sim_dense_results.csv")
if os.path.isfile(sd_csv):
    sd = pd.read_csv(sd_csv)
    GLS = {"state": "Zonal state", "state_delay": "Delayed align. + turns",
           "state_dist": "Dist.-weighted + turns", "common": "No interaction (wave)",
           "change": "Rate rule", "copy": "Turn copying + align."}
    L18 = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Generator & SVO$-$SV & $+$Near $\mid$ H9 & $+$Near $\mid$ H24 & $+$Near $\mid$ H24+BG & $R^2_{\mathrm{SVO}}$ & $R^2_{\mathrm{H9}}$ & $R^2_{\mathrm{H24+BG}}$ \\",
        r"\midrule",
    ]
    for gname in GENS:
        sub = sd[sd.gen == gname].set_index("contrast")
        if sub.empty:
            continue
        def pm(c):
            r = sub.loc[c]
            return f"{f4(r['mean'])}$\\pm${r['sem']:.4f}"
        L18.append(" & ".join([
            GLS[gname],
            pm("SVO-SV"), pm("DenseH9+Near-DenseH9"), pm("DenseH24+Near-DenseH24"), pm("DenseH24+BG+Near-DenseH24+BG"),
            f4(sub.loc["SVO-SV", "R2_a_mean"]),
            f4(sub.loc["DenseH9+Near-DenseH9", "R2_b_mean"]),
            f4(sub.loc["DenseH24+BG+Near-DenseH24+BG", "R2_b_mean"]),
        ]) + r" \\")
    L18 += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "si_tab_sim_dense.tex"), "w", encoding="utf-8").write("\n".join(L18) + "\n")

# ---------------------------------------------------------------- S19 jackdaw 6-label diagnostics & Table 17 abs R2
fd_csv = os.path.join(T, "diag_jackdaw_flock_summary.csv")
ar_csv = os.path.join(T, "diag_densejoint_abs_r2.csv")
if os.path.isfile(fd_csv) and os.path.isfile(ar_csv):
    fd = pd.read_csv(fd_csv)
    ar = pd.read_csv(ar_csv)
    L19 = [
        r"\noindent\textbf{a}, Per-flock kinematic and main $W=0.4$~s ridge diagnostics (Flock 02$^*$ evaluated in place of Flock 03).\\[3pt]",
        r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"Flock & Dur. & Med.\ $N$ & Speed & NND & Pol. & $|\omega|$ & RMS & $R^2_{\mathrm B}$ & $R^2_{\mathrm{SV}}$ & SV$-$B & $\Delta_\Omega$ \\",
        r" & (s) & & (m s$^{-1}$) & (m) & & (rad s$^{-1}$) & (mm) & & & & \\",
        r"\midrule",
    ]
    for _, r in fd.iterrows():
        fl = r["flock"] + (r"$^*$" if not bool(r["in_main"]) else "")
        L19.append(" & ".join([
            fl, f"{r['duration_s']:.1f}", f"{r['med_simultaneous_birds']:.1f}",
            f"{r['med_speed_ms']:.2f}", f"{r['med_nnd_m']:.2f}", f"{r['med_polarization']:.3f}",
            f"{r['med_abs_omega_rads']:.3f}", f"{r['quad_rms_mm']:.2f}",
            f4(r["R2_B"]), f4(r["R2_SV"]), f4(r["SV_minus_B"]), f4(r["SVO_minus_SV"]),
        ]) + r" \\")
    L19 += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{8pt}",
            r"\noindent\textbf{b}, Absolute held-out $R^2$ and inner-CV penalties $\lambda$ for the nested models of Supplementary Table~17.\\[3pt]",
            r"\begin{tabular}{@{}lrrrrrr@{}}",
            r"\toprule",
            r"Model & $p$ & 5-flock $R^2$ & Flock 04 $R^2$ & 5-flock $\lambda$ & 4-flock no-04 $R^2$ & 4-flock $\lambda$ \\",
            r"\midrule"]
    ar5 = ar[ar.config == "Main_std"].set_index("model")
    ar4 = ar[ar.config == "No04_03_std"].set_index("model")
    keep_m = ["B", "SV", "SVO", "SparseH", "SparseH+Near", "SparseH+BG0", "SparseH+BG0+Near",
              "DenseH9", "DenseH9+Near", "DenseH24", "DenseH24+Near", "DenseH24+BG", "DenseH24+BG+Near"]
    def lam_rng(s):
        vals = sorted(set(json.loads(s)))
        return f"{vals[0]:g}" if len(vals) == 1 else f"{vals[0]:g}--{vals[-1]:g}"
    for m in keep_m:
        r5, r4 = ar5.loc[m], ar4.loc[m]
        L19.append(" & ".join([
            m.replace("+", "$+$"), str(int(r5["n_features"])),
            f"{f4(r5['mean_R2'])}$\\pm${r5['sem_R2']:.4f}",
            f4(r5["R2_flock04"]),
            lam_rng(r5["per_flock_lam"]),
            f"{f4(r4['mean_R2'])}$\\pm${r4['sem_R2']:.4f}",
            lam_rng(r4["per_flock_lam"]),
        ]) + r" \\")
    L19 += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "si_tab_flockdiag.tex"), "w", encoding="utf-8").write("\n".join(L19) + "\n")

# ---------------------------------------------------------------- S20 pedestrian consistent Eq. (1) scaling
he_csv = os.path.join(T, "diag_human_eq1_scale.csv")
if os.path.isfile(he_csv):
    he = pd.read_csv(he_csv)
    L20 = [
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"Scaling & $W$ (s) & Rows & SVF$-$SV & SVO$-$SV & SV$-$B & $R^2_{\mathrm{SV}}$ & $R^2_{\mathrm{SVF}}$ & $R^2_{\mathrm{SVO}}$ \\",
        r"\midrule",
    ]
    vlabels = [("standard", "Standard"), ("dimless_OF", "Scaled F"), ("phys_SV", "Physical SV")]
    for vk, vlab in vlabels:
        first = True
        for W in [0.2, 0.4, 0.8, 1.6]:
            sub = he[(he.variant == vk) & (he.W == W)].set_index("contrast")
            if sub.empty:
                continue
            def pmh(c):
                r = sub.loc[c]
                return f"{f4(r['mean'])}$\\pm${r['sem']:.4f}"
            L20.append(" & ".join([
                vlab if first else "", f"{W}", f"{int(sub.loc['SVF-SV', 'rows']):,}",
                pmh("SVF-SV"), pmh("SVO-SV"), pmh("SV-B"),
                f4(sub.loc["SVF-SV", "R2_b_mean"]), f4(sub.loc["SVF-SV", "R2_a_mean"]), f4(sub.loc["SVO-SV", "R2_a_mean"]),
            ]) + r" \\")
            first = False
        L20.append(r"\addlinespace")
    # Add rank flatness block under Physical SV at W=0.4 s
    rk = he[he.variant == "phys_SV_ranks"].set_index("contrast")
    if not rk.empty:
        L20.append(r"\midrule")
        L20.append(r"\multicolumn{9}{@{}l}{\emph{Physical SV rank bands at $W=0.4$~s (8 runs with $\ge22$ neighbours, 190,377 rows)}}\\")
        for ck, clab in [("SVO_near-SV_near", "Ranks 1--3"), ("SVO_mid-SV_mid", "Ranks 10--12"), ("SVO_far-SV_far", "Ranks 20--22")]:
            r = rk.loc[ck]
            L20.append(" & ".join([
                clab, "0.4", f"{int(r['rows']):,}", "--",
                f"{f4(r['mean'])}$\\pm${r['sem']:.4f} ({int(r['n_pos'])}/{int(r['n'])})", "--",
                f4(r["R2_b_mean"]), "--", f4(r["R2_a_mean"]),
            ]) + r" \\")
    L20 += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "si_tab_humaneq1.tex"), "w", encoding="utf-8").write("\n".join(L20) + "\n")

print("tables written to", OUT)
