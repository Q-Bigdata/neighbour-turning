"""standardise.py -- convert the public trajectory files to (T, N, 3) position arrays.

Revision 2:
* jackdaw frames are indexed by round(t * 60) (nominal 60 Hz), which gives no (ID, frame)
  collisions; the old median-increment rounding overwrote 562 positions;
* jackdaw labels 02 and 03 of DataS1 share 49,905 of their lines; both are written, and the
  analysis uses one of them at a time (03 by default, 02 as a sensitivity check);
* locust clips are read from both archive files, interpolated detections (flag 2) are set
  to NaN, and the archive's motion state (0 stationary, -1 rotating, 1 crawling, 2 hopping)
  is kept beside the positions.
Usage: python standardise.py <data_dir> <tracks_dir> [jackdaw,tetra,human,locust]
"""
import os, re, sys, json, time
import numpy as np


def read_jackdaw(path):
    """Return {label: array (n, 12)} with columns id, x, y, z, t, u, v, w, ax, ay, az, fwb."""
    blocks, cur = {"00": []}, "00"
    with open(path) as fh:
        fh.readline()
        for line in fh:
            if line.startswith("*"):
                m = re.search(r"(\d+)", line)
                cur = m.group(1) if m else "%02d" % (len(blocks) + 1)
                blocks[cur] = []
                continue
            p = line.split()
            if len(p) >= 12:
                blocks[cur].append([float(x) for x in p[:12]])
    return {k: np.array(v) for k, v in blocks.items() if len(v)}


def jackdaw(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    info = []
    for fn, fs in [("DataS1", 60.0), ("DataS2", 40.0)]:      # DataS1: flocks at 60 Hz; DataS2: isolated pairs at 40 Hz
        path = os.path.join(data_dir, "jackdaw", fn + ".txt")
        if fn == "DataS2" and not os.path.isfile(path):
            continue
        B = read_jackdaw(path)
        for lab, a in B.items():
            ids = np.unique(a[:, 0]); im = {v: k for k, v in enumerate(ids)}
            fr = np.round(a[:, 4] * fs).astype(int); fr -= fr.min()
            col = np.array([im[v] for v in a[:, 0]])
            T = fr.max() + 1
            P = np.full((T, len(ids), 3), np.nan)
            n_coll = len(fr) - len(set(zip(fr.tolist(), col.tolist())))
            P[fr, col] = a[:, 1:4]
            np.savez_compressed(os.path.join(out_dir, f"{fn}_flock{lab}.npz"), P=P, dt=1.0 / fs)
            info.append(dict(file=f"{fn}_flock{lab}", lines=len(a), frames=int(T), tracks=len(ids),
                             collisions=int(n_coll), max_offgrid=float(np.abs(a[:, 4] * fs - np.round(a[:, 4] * fs)).max()), mean_present=float(np.isfinite(P[..., 0]).sum(1).mean())))
    return info


def locust(data_dir, out_dir, mats=("data_recording.mat", "data_recording2.mat")):
    import scipy.io as sio
    os.makedirs(out_dir, exist_ok=True)
    info = []
    import gc
    for mf in mats:
        t0 = time.time()
        L = sio.loadmat(os.path.join(data_dir, "locust", mf), squeeze_me=True, struct_as_record=False)
        recs = np.atleast_1d(L["recording"] if "recording" in L else L["recording2"])
        ix, iy, ifl, ist = (int(L[k]) - 1 for k in ("idx_x", "idx_y", "idx_flag", "idx_state"))
        for ri, r in enumerate(recs):
            if not isinstance(r.data, np.ndarray) or r.data.size == 0:
                continue
            for i in range(r.data.shape[0]):
                name = str(r.data[i, 0]); S = r.data[i, 1]
                if not isinstance(S, np.ndarray) or S.size == 0:
                    continue
                ntr, nt = S.shape
                P = np.full((nt, ntr, 3), np.nan); flag = np.zeros((nt, ntr), np.int8)
                state = np.full((nt, ntr), np.nan)
                for a_ in range(ntr):
                    for b in range(nt):
                        f = getattr(S[a_, b], "features", None)
                        if f is None or np.size(f) < 3:
                            continue
                        f = np.atleast_1d(f).astype(float)
                        if f[ifl] == 1:                     # detected (flag 2 = interpolated: dropped)
                            P[b, a_, 0] = f[ix]; P[b, a_, 1] = f[iy]; P[b, a_, 2] = 0.0
                        if f[ifl] in (1, 2):
                            flag[b, a_] = int(f[ifl])
                            if np.size(f) > ist:
                                state[b, a_] = f[ist]
                np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), P=P, flag=flag, state=state, dt=0.04,
                                    source=mf, video=name.split("_")[0])
                pres = flag > 0
                info.append(dict(file=name, source=mf, tracks=int(ntr), frames=int(nt),
                                 detected=int((flag == 1).sum()), interpolated=int((flag == 2).sum()),
                                 frac_interp=float((flag == 2).sum() / max(1, pres.sum())),
                                 frac_crawl=float(np.nanmean(state[pres] == 1)) if pres.any() else np.nan))
        del L, recs; gc.collect()
        print(mf, "done", round(time.time() - t0), "s", flush=True)
    return info


def tetra(data_dir, out_dir):
    """Rummy-nose tetras: one CSV per trial inside <group size>.zip (columns X1..Xn, Y1..Yn, mm, 50 Hz)."""
    import zipfile
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(data_dir, "tetra", "metadata.txt"))
    info = []
    for gs in [4, 5, 8, 10]:
        z = zipfile.ZipFile(os.path.join(data_dir, "tetra", f"{gs}.zip"))
        for nm in [n for n in z.namelist() if n.endswith(".csv")]:
            df = pd.read_csv(z.open(nm)); T = len(df)
            P = np.full((T, gs, 3), np.nan)
            for i in range(1, gs + 1):
                P[:, i - 1, 0] = df[f"X{i}"].values; P[:, i - 1, 1] = df[f"Y{i}"].values; P[:, i - 1, 2] = 0.0
            ex = os.path.basename(nm)[:-4]
            bl = meta.loc[meta.ExpID == ex, [f"BL{i}" for i in range(1, 11)]].values
            bl = float(np.nanmean(bl)) if bl.size else np.nan
            np.savez_compressed(os.path.join(out_dir, f"{ex}.npz"), P=P, dt=0.02, bl=bl, gs=gs)
            info.append(dict(file=ex, group_size=gs, frames=T))
    return info


def human(data_dir, out_dir):
    """Pedestrians, UNI_CORR_500 runs 01-09: columns id, frame, x, y, z (m, 25 Hz)."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    info = []
    for i in range(1, 10):
        fn = f"traj_UNI_CORR_500_{i:02d}"
        H = pd.read_csv(os.path.join(data_dir, "human", fn + ".txt"), sep=r"\s+", comment="#", header=None,
                        names=["id", "frame", "x", "y", "z"])
        ids = np.unique(H.id); im = {v: k for k, v in enumerate(ids)}
        f0 = H.frame.min(); T = H.frame.max() - f0 + 1
        P = np.full((T, len(ids), 3), np.nan); col = np.array([im[v] for v in H.id.values])
        P[H.frame.values - f0, col, 0] = H.x.values; P[H.frame.values - f0, col, 1] = H.y.values; P[H.frame.values - f0, col, 2] = 0.0
        np.savez_compressed(os.path.join(out_dir, fn + ".npz"), P=P, dt=0.04)
        info.append(dict(file=fn, frames=int(T), tracks=len(ids)))
    return info


if __name__ == "__main__":
    data_dir, tracks_dir = sys.argv[1], sys.argv[2]
    which = sys.argv[3].split(",") if len(sys.argv) > 3 else ["jackdaw", "locust"]
    out = {}
    if "jackdaw" in which:
        out["jackdaw"] = jackdaw(data_dir, os.path.join(tracks_dir, "jackdaw"))
    if "tetra" in which:
        out["tetra"] = tetra(data_dir, os.path.join(tracks_dir, "tetra"))
    if "human" in which:
        out["human"] = human(data_dir, os.path.join(tracks_dir, "human"))
    if "locust" in which:
        mats = sys.argv[4].split(",") if len(sys.argv) > 4 else ("data_recording.mat", "data_recording2.mat")
        out["locust"] = locust(data_dir, os.path.join(tracks_dir, "locust"), mats)
    json.dump(out, open(os.path.join(tracks_dir, "standardise_" + "-".join(which) + ("_" + sys.argv[4].replace(",", "-") if len(sys.argv) > 4 else "") + ".json"), "w"), indent=1)
    print(json.dumps(out, indent=1)[:4000])
