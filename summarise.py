"""summarise.py -- paired contrasts for every analysis, from the score tables.
Usage: python summarise.py <tables_dir>
Writes contrasts_all.csv (one row per species, tag, experiment, window and contrast) and
model_means_all.csv. Contrasts are R2(a) - R2(b) per held-out recording (fold), summarised by the
mean, s.e.m., number of positive folds and an exact sign-flip p."""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summ

CONTRASTS = {
    "grid": [("SVO", "SV"), ("SVF", "SV"), ("SVFO", "SVF"), ("C", "S"), ("SC", "S"), ("SC", "C"), ("SV", "B"),
             ("S", "B"), ("BO", "B"), ("BF", "B")],
    "main": [("SVO", "SV"), ("SVF", "SV"), ("SVFO", "SVF"), ("C", "S"), ("SC", "S"), ("SC", "C"), ("SV", "B"),
             ("S", "B"), ("SV", "S"), ("BO", "B"), ("BF", "B"), ("SVO", "B"), ("C", "B")],
    "orig": [("C", "S"), ("SC", "S"), ("SC", "C"), ("S", "B"), ("C", "B")],
    "orig_nested": [("C", "S"), ("SC", "S"), ("SC", "C")],
    "fixed_lam": [("SVO", "SV"), ("C", "S")],
    "hist": [("SHO", "SH"), ("SVHSO", "SVHS"), ("SVHO", "SVH"), ("BH", "B"), ("BMS", "B"), ("BMSO", "BMS"),
             ("SF", "S"), ("SFO", "SF"), ("SVO", "SF"), ("EGO", "B"), ("SEGO", "S"), ("BO", "B"), ("SH", "B")],
    "group": [("BGO", "BG"), ("BG", "B"), ("SVGO", "SVG"), ("BO", "B")],
    "group_local": [("BGLO", "BGL"), ("BGL", "B")],
    "front": [("BOf", "B"), ("BOb", "B"), ("BOfb", "BOf"), ("BO", "B")],
    "ranks": [("BO_near", "B"), ("BO_mid", "B"), ("BO_far", "B"), ("BO_far_near", "BO_far"),
              ("SVO_near", "SV_near"), ("SVO_mid", "SV_mid"), ("SVO_far", "SV_far"),
              ("C_near", "S_near"), ("C_mid", "S_mid"), ("C_far", "S_far"), ("SV_near", "B"), ("SV_far", "B")],
    "ranks_nearfar": [("BO_far_near", "BO_far"), ("BO_far", "B"), ("SV_far_near", "SV_far")],
    "single": [("BO_r1", "B"), ("BO_r2", "B"), ("BO_r3", "B"), ("BO", "B")],
    "collective": [("SVO", "SV"), ("C", "S"), ("SV", "B")],
    "onset": [("SVO", "SV"), ("C", "S"), ("SV", "B")],
    "still": [("SVO", "SV"), ("C", "S"), ("SV", "B")],
    "crawl": [("SVO", "SV"), ("C", "S"), ("SV", "B")],
    "null": [("SVO", "SV"), ("C", "S"), ("SC", "S"), ("SC", "C"), ("SV", "B"), ("S", "B"), ("C", "B")],
    "guard": [("SVO", "SV"), ("C", "S"), ("SV", "B")],
    "3d": [("C3", "S3"), ("SC3", "S3"), ("C", "S")],
    "fd": [("C_fd0", "S"), ("C_fd1", "S"), ("C_fd2", "S"), ("SC_fd0", "S"), ("SC_fd1", "S"), ("SC_fd2", "S")],
    "k1": [("SVO", "SV"), ("C", "S")],
    "k5": [("SVO", "SV"), ("C", "S")],
    "gbm": [("PSO", "PS"), ("PSF", "PS"), ("PSFO", "PSF"), ("PSFO", "PSO"), ("PS", "PB"), ("PC", "PS")],
}


def load(tables):
    fs = [f for f in glob.glob(os.path.join(tables, "scores_*.csv"))]
    # keep_default_na=False so that the experiment named "null" is not read as missing
    ds = [pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in fs]
    d = pd.concat(ds, ignore_index=True)
    d = d.drop_duplicates(subset=["species", "tag", "exp", "resp", "W", "fold", "model"], keep="last")
    return d


def main(tables):
    d = load(tables)
    out = []
    for exp, pairs in CONTRASTS.items():
        g = d[d.exp == exp]
        if g.empty: continue
        for a, b in pairs:
            c = summ.contrast(g, a, b)
            if len(c): out.append(c)
    C = pd.concat(out, ignore_index=True)
    C.to_csv(os.path.join(tables, "contrasts_all.csv"), index=False)
    M = summ.model_means(d)
    M.to_csv(os.path.join(tables, "model_means_all.csv"), index=False)
    return C, M


if __name__ == "__main__":
    C, M = main(sys.argv[1])
    print(len(C), "contrasts;", len(M), "model means")
