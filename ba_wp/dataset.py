"""Snapshots (features) and labels, kept apart until the very end.

Sampling: for each labelled fight and each team view, snapshots at t = t_min, t_min+dt, ... while
t < duration_s. duration_s only decides WHICH snapshots exist (in real time a snapshot exists iff
the battle is still running); it is never a feature. Features come from observation.belief_features,
which reads only rows with time <= t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TrueState
from .observation import belief_features, observe

TEAMS = ("Alpha", "Bravo")


def label_of(match: dict) -> tuple[str, str | None]:
    """(status, winner team). status: ok | draw | unknown."""
    w = match.get("winner_team")
    if w in TEAMS:
        return "ok", w
    if w == "Draw":
        return "draw", None
    return "unknown", None


def snapshot_times(duration_s: float, dt: float, t_min: float) -> np.ndarray:
    if not np.isfinite(duration_s) or duration_s <= t_min:
        return np.array([])
    n = int(np.floor((duration_s - t_min - 1e-9) / dt)) + 1
    return t_min + dt * np.arange(n)


def build(fights: dict[int, TrueState], dt: float = 60.0, t_min: float = 60.0):
    """Return (X, meta, label_table, fight_status).

    X     : feature rows (whitelist columns only, no ids / labels)
    meta  : fight_id, view_team, t_s per row (same index as X) - used for grouping and reporting
    labels: fight_id, view_team, y
    """
    feats, metas, labels, status = [], [], [], []
    for fid, ts in sorted(fights.items()):
        st, winner = label_of(ts.match)
        T = snapshot_times(float(ts.match.get("duration_s", np.nan)), dt, t_min)
        status.append({"fight_id": fid, "label_status": st, "winner_team": ts.match.get("winner_team"),
                       "n_times": len(T), "map_name": ts.match.get("map_name")})
        if st != "ok" or len(T) == 0:
            continue
        for team in TEAMS:
            f = belief_features(observe(ts, team), T)
            feats.append(f)
            metas.append(pd.DataFrame({"fight_id": fid, "view_team": team, "t_s": T}))
            labels.append({"fight_id": fid, "view_team": team, "y": int(team == winner)})
    if not feats:
        raise ValueError("no labelled snapshots")
    X = pd.concat(feats, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    return X, meta, pd.DataFrame(labels), pd.DataFrame(status)


def attach_labels(meta: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    y = meta.merge(labels, on=["fight_id", "view_team"], how="left")["y"]
    if y.isna().any():
        raise ValueError("snapshot without label")
    return y.to_numpy(int)


def match_weights(meta: pd.DataFrame) -> np.ndarray:
    """Each fight gets total weight 1, split evenly over its views and snapshots (mean weight 1)."""
    n = meta.groupby("fight_id")["t_s"].transform("size").to_numpy(float)
    w = 1.0 / n
    return w * len(w) / w.sum()
