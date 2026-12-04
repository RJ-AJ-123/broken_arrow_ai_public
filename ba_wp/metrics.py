"""Match-equal-weighted metrics and match-level bootstrap.

Aggregation: a snapshot metric is first averaged over all snapshots of one fight (both team views,
all times), then averaged over fights. A 45-minute fight and a 10-minute fight weigh the same.
AUROC uses snapshot pairs weighted by the same per-fight weights. Metrics that need both classes
return None ("not computable").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def _snap_losses(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return {"log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "brier": (p - y) ** 2,
            "accuracy": ((p >= 0.5) == (y == 1)).astype(float)}


def weighted_auc(y, p, w):
    y, p, w = np.asarray(y), np.asarray(p, float), np.asarray(w, float)
    if len(np.unique(y)) < 2:
        return None
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    # handle ties: process groups of equal p
    pos_w_below = 0.0
    num = 0.0
    i = 0
    n = len(p)
    while i < n:
        j = i
        while j + 1 < n and p[j + 1] == p[i]:
            j += 1
        wp = w[i:j + 1][y[i:j + 1] == 1].sum()
        wn = w[i:j + 1][y[i:j + 1] == 0].sum()
        # positives in this group beat negatives below, tie with negatives in group
        neg_below = w[:i][y[:i] == 0].sum()
        num += wp * neg_below + 0.5 * wp * wn
        pos_w_below += wp
        i = j + 1
    tot = w[y == 1].sum() * w[y == 0].sum()
    return float(num / tot) if tot > 0 else None


def match_equal(df: pd.DataFrame, pcol: str) -> dict:
    """df: fight_id, y, <pcol>. Returns match-equal metrics."""
    if len(df) == 0:
        return {"n_fights": 0, "n_snapshots": 0, "log_loss": None, "brier": None, "accuracy": None, "auroc": None}
    s = _snap_losses(df["y"].to_numpy(float), df[pcol].to_numpy(float))
    t = pd.DataFrame({"fight_id": df["fight_id"].to_numpy(), **s})
    per = t.groupby("fight_id").mean()
    n = df.groupby("fight_id")["y"].transform("size").to_numpy(float)
    auc = weighted_auc(df["y"].to_numpy(), df[pcol].to_numpy(float), 1.0 / n)
    return {"n_fights": int(len(per)), "n_snapshots": int(len(df)),
            "log_loss": float(per["log_loss"].mean()), "brier": float(per["brier"].mean()),
            "accuracy": float(per["accuracy"].mean()), "auroc": auc}


def per_fight(df: pd.DataFrame, pcols: list[str]) -> pd.DataFrame:
    rows = []
    for fid, g in df.groupby("fight_id"):
        r = {"fight_id": fid, "n_snapshots": len(g)}
        for c in pcols:
            s = _snap_losses(g["y"].to_numpy(float), g[c].to_numpy(float))
            r[f"{c}_log_loss"] = float(s["log_loss"].mean())
            r[f"{c}_brier"] = float(s["brier"].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap(per: pd.DataFrame, cols: list[str], n: int, seed: int, ref: str | None = None) -> dict:
    """Resample FIGHTS (rows of `per`) with replacement; percentile 95% CI of the mean.
    With `ref`, also the CI of (col - ref) per resample."""
    rng = np.random.default_rng(seed)
    m = len(per)
    if m < 2:
        return {}
    idx = rng.integers(0, m, size=(n, m))
    out = {}
    for c in cols:
        v = per[c].to_numpy(float)
        bs = v[idx].mean(axis=1)
        out[c] = {"mean": float(v.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        if ref and c != ref:
            d = v - per[ref].to_numpy(float)
            bd = d[idx].mean(axis=1)
            out[c][f"minus_{ref}"] = {"mean": float(d.mean()),
                                      "ci95": [float(np.quantile(bd, .025)), float(np.quantile(bd, .975))],
                                      "frac_resamples_below_0": float((bd < 0).mean())}
    return out
