"""summ.py -- paired contrasts across held-out recordings (folds)."""
import itertools
import numpy as np, pandas as pd


def signflip_p(d):
    """Exact two-sided sign-flip permutation p for the mean of paired differences d."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]; n = len(d)
    if n == 0: return np.nan
    obs = abs(d.mean()); cnt = 0; tot = 0
    for s in itertools.product([1, -1], repeat=n):
        tot += 1; cnt += abs((d * np.array(s)).mean()) >= obs - 1e-15
    return cnt / tot


def contrast(df, a, b, keys=("species", "tag", "exp", "resp", "W")):
    """R2_a - R2_b per fold, summarised: mean, s.e.m., n folds, n positive, sign-flip p."""
    out = []
    for k, g in df.groupby(list(keys)):
        p = g.pivot_table(index="fold", columns="model", values="R2")
        if a not in p or b not in p: continue
        d = (p[a] - p[b]).dropna()
        if len(d) == 0: continue
        out.append(dict(zip(keys, k), a=a, b=b, mean=d.mean(), sem=d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                        n=len(d), n_pos=int((d > 0).sum()), p_signflip=signflip_p(d.values), min=d.min(), max=d.max(),
                        R2_a=p[a].mean(), R2_b=p[b].mean()))
    return pd.DataFrame(out)


def model_means(df, keys=("species", "tag", "exp", "resp", "W")):
    g = df.groupby(list(keys) + ["model"])["R2"]
    return pd.DataFrame(dict(mean=g.mean(), sem=g.std(ddof=1) / np.sqrt(g.count()), n=g.count())).reset_index()
