"""Group splits: fights are grouped first (duplicates merged), folds are assigned to groups,
and only then are snapshots generated. Every view / snapshot of a fight inherits its fold.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def duplicate_groups(records: pd.DataFrame) -> pd.DataFrame:
    """records: one row per replay file / export row with fight_id and optional
    replay_sha256 and fingerprint columns. Rows sharing ANY of fight_id, sha256 or fingerprint
    are one group. Returns fight_id -> group_id (group_id = smallest fight_id in the group)."""
    uf = _UF()
    keys = [c for c in ("replay_sha256", "fingerprint") if c in records]
    first = {}
    for r in records.itertuples(index=False):
        fid = int(r.fight_id)
        uf.find(fid)
        for k in keys:
            v = getattr(r, k)
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
                continue
            if (k, v) in first:
                uf.union(fid, first[(k, v)])
            else:
                first[(k, v)] = fid
    fids = sorted({int(f) for f in records["fight_id"]})
    return pd.DataFrame({"fight_id": fids, "group_id": [uf.find(f) for f in fids]})


def fingerprint(match: dict) -> str:
    """Content fingerprint for duplicate exports of the same battle under different ids."""
    key = [match.get("map_name"), match.get("battle_start_unix"), match.get("duration_s")]
    return hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()[:16]


def choose_k(class_counts: dict, k_max: int) -> int:
    k = min([k_max] + [int(v) for v in class_counts.values()])
    if k < 2:
        raise ValueError(f"not enough groups per class for 2 folds: {class_counts}")
    return k


def stratified_group_folds(groups: pd.DataFrame, k_max: int, seed: int) -> tuple[pd.DataFrame, int]:
    """groups: group_id, strat (class of the group). Returns (group_id, fold) and k."""
    g = groups.drop_duplicates("group_id").sort_values("group_id").reset_index(drop=True)
    k = choose_k(g["strat"].value_counts().to_dict(), k_max)
    rng = np.random.default_rng(seed)
    out, offset = [], 0
    for cls in sorted(g["strat"].unique(), key=str):
        ids = g.loc[g["strat"] == cls, "group_id"].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        for i, gid in enumerate(ids):
            out.append({"group_id": int(gid), "fold": int((i + offset) % k)})
        offset += len(ids)
    return pd.DataFrame(out).sort_values("group_id").reset_index(drop=True), k


def make_manifest(fight_groups: pd.DataFrame, strat: dict, k_max: int, seed: int) -> dict:
    """fight_groups: fight_id, group_id. strat: fight_id -> class label for stratification."""
    fg = fight_groups.copy()
    fg["strat"] = fg["fight_id"].map(strat)
    gs = fg.groupby("group_id")["strat"].agg(lambda s: s.mode().iloc[0]).reset_index()
    folds, k = stratified_group_folds(gs, k_max, seed)
    fg = fg.merge(folds, on="group_id")
    rows = fg.sort_values("fight_id")[["fight_id", "group_id", "strat", "fold"]].to_dict("records")
    rows = [{k2: (int(v) if isinstance(v, (np.integer,)) else v) for k2, v in r.items()} for r in rows]
    body = {"k": k, "seed": seed, "k_max": k_max, "assignments": rows}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    return body


def fold_of(manifest: dict) -> dict:
    return {r["fight_id"]: r["fold"] for r in manifest["assignments"]}
