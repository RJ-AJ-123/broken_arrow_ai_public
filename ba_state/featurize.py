"""Turn ba_replay tables into fixed-interval state snapshots for both the win-rate model and
movement imitation learning.

Input : the CSV tables written by `python -m ba_replay.cli --stream` (default out/all).
Output: out/state/
          maps/<Map>_c<cell>.npz      static map channels (maps.STATIC_CHANNELS), ground, los height
          <fight_id>.npz              one file per replay (layout in docs/state_representation.md)
          actions.csv                 move orders and deployments aligned to snapshot index
          index.csv                   one row per replay: map, T, N, label, paths

Rules
  * Only information with timestamp <= t is used for the snapshot at t (as-of joins, no lookahead).
  * Positions are only sent while a unit moves, so they are forward-filled. Embarked units take
    the carrier's position.
  * Vision is not in the replay. `seen_by_enemy` is the approximate LOS model from maps.Viewshed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .maps import T_BUILDING, T_FOREST, T_ROAD, Viewshed, load_map, static_grid

ENTITY_FEATURES = [
    "team", "player_slot", "unit_type_id", "cost",
    "x", "z", "y", "agl", "is_air", "heading_sin", "heading_cos", "speed", "moving",
    "hp", "hp0", "hp_frac", "fuel", "supply", "ammo_frac",
    "crit_optics", "crit_mobility", "crit_targeting", "crit_loading",
    "embarked", "age_s", "since_fired_s", "since_hit_s", "shots_30s", "targeted_30s", "has_target",
    "dest_dx", "dest_dz", "path_age_s",
    "terrain", "in_forest", "in_building", "on_road", "seen_by_enemy",
]
TEAM_GLOBALS = ["n_alive", "cost_alive", "hp_cost_alive", "n_air", "cost_deployed", "cost_lost",
                "n_lost", "shots_30s", "seen_frac", "vision_frac", "elo_mean"]
AIR_AGL_M = 20.0          # inferred: above this height over ground a unit is treated as airborne
WINDOW_S = 30.0           # look-back window for shots / targeting counters
MAX_SPEED = 150.0         # m/s; faster jumps are treated as glitches (nan)
BIG = 100000.0            # composite-key stride (seconds); keys = index * BIG + (t + 500)


USECOLS = {  # keep memory low: only the columns the featurizer uses
    "positions": ["fight_id", "t_s", "net_id", "x", "y", "z"],
    "paths": ["fight_id", "t_s", "net_id", "end_x", "end_z"],
    "headings": ["fight_id", "t_s", "net_id", "heading_deg"],
    "unit_props": ["fight_id", "t_s", "net_id", "prop", "value"],
    "shots": ["fight_id", "t_s", "shooter_net_id", "target_net_id"],
    "ammo": ["fight_id", "t_s", "net_id", "weapon_id", "ammo", "source"],
    "target_assign": ["fight_id", "t_s", "net_id", "event"],
}


def _read(dir_: Path, name: str, fights=None):
    p = dir_ / f"{name}.csv"
    if not p.exists():
        print(f"  (missing {p.name}, skipped)", flush=True)
        return None
    cols = USECOLS.get(name)
    parts = []
    for ch in pd.read_csv(p, usecols=cols, chunksize=2_000_000):
        if fights:
            ch = ch[ch["fight_id"].isin(fights)]
        for c in ch.columns:
            if ch[c].dtype == np.float64 and c not in ("t_s",):
                ch[c] = ch[c].astype(np.float32) if c in ("x", "y", "z", "end_x", "end_z", "heading_deg", "value") else ch[c]
        if name == "unit_props":
            ch = ch[ch["prop"].isin(["hp", "fuel", "supply"])]
            ch["prop"] = ch["prop"].astype("category")
        parts.append(ch)
    return pd.concat(parts, ignore_index=True)


class AsOf:
    """Last value at or before each query time, per key, without lookahead."""

    def __init__(self, keys: np.ndarray, times: np.ndarray):
        order = np.lexsort((times, keys))
        self.order = order
        self.k = keys[order]
        self.ek = self.k * BIG + (times[order] + 500.0)

    def index(self, qkeys: np.ndarray, qtimes: np.ndarray) -> np.ndarray:
        """Row index into the original table, -1 when no row at or before qtime."""
        if len(self.ek) == 0:
            return np.full(np.shape(qkeys), -1)
        qk = qkeys * BIG + (qtimes + 500.0)
        i = np.searchsorted(self.ek, qk, side="right") - 1
        ok = (i >= 0) & (self.k[np.clip(i, 0, None)] == qkeys)
        return np.where(ok, self.order[np.clip(i, 0, None)], -1)


def _asof_values(df, key_index: dict, qkeys, qtimes, cols, keycol="net_id", default=np.nan):
    if df is None or len(df) == 0:
        return {c: np.full(np.shape(qkeys), default, float) for c in cols}
    k = df[keycol].map(key_index).to_numpy()
    good = ~pd.isna(k)
    sub = df[good]
    a = AsOf(k[good].astype(np.int64), sub["t_s"].to_numpy(float))
    idx = a.index(qkeys, qtimes)
    out = {}
    for c in cols:
        v = sub[c].to_numpy()
        try:
            v = v.astype(float)
        except (TypeError, ValueError):
            pass
        r = np.where(idx >= 0, v[np.clip(idx, 0, None)], default)
        out[c] = r
    return out


def _window_count(times_by_key: dict, qkeys, qtimes, window):
    """Number of events per key in (t - window, t]."""
    out = np.zeros(len(qkeys))
    for k in np.unique(qkeys):
        ts = times_by_key.get(k)
        if ts is None:
            continue
        m = qkeys == k
        q = qtimes[m]
        out[m] = np.searchsorted(ts, q, "right") - np.searchsorted(ts, q - window, "right")
    return out


def _last_before(times_by_key: dict, qkeys, qtimes):
    out = np.full(len(qkeys), np.nan)
    for k in np.unique(qkeys):
        ts = times_by_key.get(k)
        if ts is None:
            continue
        m = qkeys == k
        i = np.searchsorted(ts, qtimes[m], "right") - 1
        out[m] = np.where(i >= 0, ts[np.clip(i, 0, None)], np.nan)
    return out


def _player_id_map(deploys, units_f, firstpos):
    """Map raw player ids (economy / deploys) to anonymised player hash by matching each deployment
    to the unit of the same type that first appears within 15 s and 100 m (inferred link)."""
    if deploys is None or len(deploys) == 0:
        return {}
    votes = {}
    cand = units_f.merge(firstpos, on="net_id", how="inner")
    by_type = {k: g for k, g in cand.groupby("unit_type_id")}
    for r in deploys.itertuples():
        g = by_type.get(r.unit_type_id)
        if g is None:
            continue
        dt = g["t0"].to_numpy() - r.t_s
        d = np.hypot(g["x0"].to_numpy() - r.x, g["z0"].to_numpy() - r.z)
        m = (dt >= -1) & (dt <= 15) & (d <= 100)
        if m.any():
            p = g["player"].to_numpy()[m][np.argmin(d[m])]
            votes.setdefault(r.player_id, {}).setdefault(p, 0)
            votes[r.player_id][p] += 1
    return {k: max(v, key=v.get) for k, v in votes.items()}


def featurize_fight(fid, T, tabs, match, parts, mp, vs: Viewshed, cell, vision_radius_m):
    """Return (npz dict, actions DataFrame, info dict) for one replay."""
    g = {k: (v[v.fight_id == fid] if v is not None and "fight_id" in v else None) for k, v in tabs.items()}
    units = g["units"].copy()
    units["own_first"] = (units["source"] != "own").astype(int)
    units = units.sort_values(["net_id", "own_first"]).drop_duplicates("net_id")
    units = units.reset_index(drop=True)
    net_ids = units["net_id"].to_numpy()
    key = {n: i for i, n in enumerate(net_ids)}
    U = len(net_ids)
    team = (units["team"] == "Bravo").astype(int).to_numpy()
    p_order = parts.sort_values(["team", "player"])["player"].tolist()
    slot_of = {p: i for i, p in enumerate(p_order)}
    pslot = units["player"].map(slot_of).fillna(-1).to_numpy()

    pos = g["positions"]
    first = pos.sort_values("t_s").drop_duplicates("net_id")[["net_id", "t_s", "x", "z"]]
    first.columns = ["net_id", "t0", "x0", "z0"]
    t_first = units["net_id"].map(first.set_index("net_id")["t0"]).to_numpy(float)
    spawn = units["spawn_s"].to_numpy(float)
    start = np.fmin(t_first, spawn)
    rem = g["removals"].groupby("net_id")["t_s"].min() if g["removals"] is not None else pd.Series(dtype=float)
    end = np.fmin(units["net_id"].map(rem).to_numpy(float), units["death_s"].to_numpy(float))
    end = np.where(np.isnan(end), np.inf, end)

    nT = len(T)
    qk = np.repeat(np.arange(U), nT)
    qt = np.tile(T, U)
    P = _asof_values(pos, key, qk, qt, ["x", "y", "z"])
    P5 = _asof_values(pos, key, qk, qt - 5.0, ["x", "z"])
    tr = g["transport"]
    TR = _asof_values(tr, key, qk, qt, ["event", "carrier_net_id"], default=None)
    embarked = np.array([e == "embark" for e in TR["event"]])
    carrier = np.array([key.get(c, -1) if (isinstance(c, float) and not np.isnan(c)) else -1
                        for c in TR["carrier_net_id"]])
    # embarked units take the carrier's position (carrier row for the same snapshot)
    tix = np.tile(np.arange(nT), U)
    emb = embarked & (carrier >= 0)
    src = np.where(emb, carrier * nT + tix, np.arange(U * nT))
    for c in ("x", "y", "z"):
        P[c] = P[c][src]
    for c in ("x", "z"):
        P5[c] = P5[c][src]

    H = _asof_values(g["headings"], key, qk, qt, ["heading_deg"])
    props = g["unit_props"]
    def prop(name):
        d = props[props["prop"] == name] if props is not None else None
        return d
    hp_df = prop("hp")
    HP = _asof_values(hp_df, key, qk, qt, ["value"])["value"]
    hp0 = units["net_id"].map(hp_df.sort_values("t_s").drop_duplicates("net_id").set_index("net_id")["value"]
                              ).to_numpy(float) if hp_df is not None and len(hp_df) else np.full(U, np.nan)
    FU = _asof_values(prop("fuel"), key, qk, qt, ["value"])["value"]
    SU = _asof_values(prop("supply"), key, qk, qt, ["value"])["value"]
    # hits: times when hp decreased
    hit_times = {}
    if hp_df is not None and len(hp_df):
        h = hp_df.sort_values(["net_id", "t_s"])
        dec = h["value"].diff().lt(0) & h["net_id"].eq(h["net_id"].shift())
        for n, ts in h[dec].groupby("net_id")["t_s"]:
            if n in key:
                hit_times[key[n]] = np.sort(ts.to_numpy())
    # ammo: per (unit, weapon) as-of, summed; loadout = per-weapon loadout rounds
    ammo_frac = np.full(U * nT, np.nan)
    am = g.get("ammo")
    if am is not None and len(am):
        am = am[am["net_id"].isin(key)].copy()
        am["k"] = am["net_id"].map(key)
        # capacity = largest stock ever seen for that weapon (loadout rows exist only for some units)
        load = am.groupby(["k", "weapon_id"])["ammo"].max()
        cur = np.zeros(U * nT)
        tot = np.zeros(U * nT)
        for (k, w), cap in load.items():
            if not cap or np.isnan(cap):
                continue
            sub = am[(am["k"] == k) & (am["weapon_id"] == w)].sort_values("t_s")
            ts, vals = sub["t_s"].to_numpy(), sub["ammo"].to_numpy(float)
            sl = slice(k * nT, (k + 1) * nT)
            i = np.searchsorted(ts, T, "right") - 1
            cur[sl] += np.where(i >= 0, np.minimum(vals[np.clip(i, 0, None)], cap), 0)
            tot[sl] += np.where(i >= 0, cap, 0)
        ammo_frac = np.where(tot > 0, cur / np.maximum(tot, 1), np.nan)
    CR = _asof_values(g["criticals"], key, qk, qt, ["optics", "mobility", "targeting", "loading"], default=0)
    TA = _asof_values(g.get("target_assign"), key, qk, qt, ["event"], default=None)["event"]
    has_target = np.array([e == "set" for e in TA], float)
    PA = _asof_values(g["paths"], key, qk, qt, ["t_s", "end_x", "end_z"])

    sh = g["shots"]
    fired, targeted = {}, {}
    if sh is not None and len(sh):
        for n, ts in sh.groupby("shooter_net_id")["t_s"]:
            if n in key:
                fired[key[n]] = np.sort(ts.to_numpy())
        for n, ts in sh.dropna(subset=["target_net_id"]).groupby("target_net_id")["t_s"]:
            if int(n) in key:
                targeted[key[int(n)]] = np.sort(ts.to_numpy())
    shots_30 = _window_count(fired, qk, qt, WINDOW_S)
    targeted_30 = _window_count(targeted, qk, qt, WINDOW_S)
    last_fire = _last_before(fired, qk, qt)
    last_hit = _last_before(hit_times, qk, qt)

    x, y, z = P["x"], P["y"], P["z"]
    alive = (qt >= np.repeat(start, nT)) & (qt < np.repeat(end, nT)) & ~np.isnan(x)
    gx = np.nan_to_num(x)
    gz = np.nan_to_num(z)
    ground = mp.ground_at(gx, gz)
    agl = y - ground
    is_air = (agl > AIR_AGL_M) & ~emb
    terr = mp.terrain_at(gx, gz).astype(float)
    speed = np.hypot(x - P5["x"], z - P5["z"]) / 5.0
    speed = np.where(speed > MAX_SPEED, np.nan, speed)   # teleports / decoder glitches
    hd = np.deg2rad(H["heading_deg"])
    cost = np.repeat(units["cost"].to_numpy(float), nT)
    hp0r = np.repeat(hp0, nT)

    # ---- approximate vision per side on the coarse grid --------------------------------------
    Gz, Gx = vs.shape
    ci = np.clip((gz // cell).astype(int), 0, Gz - 1)
    cj = np.clip((gx // cell).astype(int), 0, Gx - 1)
    teamr = np.repeat(team, nT)
    vis = np.zeros((nT, 2, Gz, Gx), bool)
    yy, xx = np.mgrid[0:Gz, 0:Gx]
    for ti in range(nT):
        rows = np.where((tix == ti) & alive & ~emb)[0]
        for s in (0, 1):
            r = rows[teamr[rows] == s]
            grd = r[~is_air[r]]
            v = vs.union(zip(ci[grd], cj[grd])) if len(grd) else np.zeros((Gz, Gx), bool)
            for a in r[is_air[r]]:
                v |= (yy - ci[a]) ** 2 + (xx - cj[a]) ** 2 <= (vision_radius_m / cell) ** 2
            vis[ti, s] = v
    seen = vis[tix, 1 - teamr, ci, cj]

    F = {
        "team": teamr, "player_slot": np.repeat(pslot, nT), "unit_type_id": np.repeat(units["unit_type_id"], nT),
        "cost": cost, "x": x, "z": z, "y": y, "agl": agl, "is_air": is_air,
        "heading_sin": np.sin(hd), "heading_cos": np.cos(hd), "speed": speed, "moving": speed > 0.5,
        "hp": HP, "hp0": hp0r, "hp_frac": HP / np.where(hp0r > 0, hp0r, np.nan), "fuel": FU, "supply": SU,
        "ammo_frac": ammo_frac,
        "crit_optics": CR["optics"], "crit_mobility": CR["mobility"], "crit_targeting": CR["targeting"],
        "crit_loading": CR["loading"], "embarked": emb, "age_s": qt - np.repeat(start, nT),
        "since_fired_s": qt - last_fire, "since_hit_s": qt - last_hit, "shots_30s": shots_30,
        "targeted_30s": targeted_30, "has_target": has_target,
        "dest_dx": PA["end_x"] - x, "dest_dz": PA["end_z"] - z, "path_age_s": qt - PA["t_s"],
        "terrain": terr, "in_forest": terr == T_FOREST, "in_building": terr == T_BUILDING,
        "on_road": terr == T_ROAD, "seen_by_enemy": seen,
    }
    feat = np.stack([np.asarray(F[n], float) for n in ENTITY_FEATURES], axis=1).astype(np.float32)

    # pack alive rows into [T, N, F]
    counts = np.bincount(tix[alive], minlength=nT)
    N = int(counts.max()) if len(counts) else 0
    ent = np.full((nT, N, len(ENTITY_FEATURES)), np.nan, np.float32)
    ids = np.full((nT, N), -1, np.int64)
    rows = np.where(alive)[0]
    rows = rows[np.lexsort((qk[rows], tix[rows]))]
    t_of = tix[rows]
    pos_in_t = np.arange(len(rows)) - np.searchsorted(t_of, t_of, "left")
    ent[t_of, pos_in_t] = feat[rows]
    ids[t_of, pos_in_t] = net_ids[qk[rows]]

    # ---- per-team globals ------------------------------------------------------------------
    deaths = g["deaths"]
    elo = parts.groupby("team")["old_rating"].mean()
    glob_names, glob = ["t_s"], [T]
    dep_t = np.where(np.isnan(start), np.inf, start)
    for s, tn in ((0, "Alpha"), (1, "Bravo")):
        mt = (teamr == s)
        a = alive & mt
        def per_t(v, m=a):
            return np.bincount(tix[m], weights=np.asarray(v, float)[m], minlength=nT)
        tm = team == s
        lost_t = end[tm]
        cost_u = units["cost"].to_numpy(float)[tm]
        vals = {
            "n_alive": per_t(np.ones(U * nT)),
            "cost_alive": per_t(cost),
            "hp_cost_alive": per_t(cost * np.nan_to_num(F["hp_frac"], nan=1.0)),
            "n_air": per_t(is_air.astype(float)),
            "cost_deployed": np.array([cost_u[dep_t[tm] <= t].sum() for t in T]),
            "cost_lost": np.array([cost_u[lost_t <= t].sum() for t in T]),
            "n_lost": np.array([(lost_t <= t).sum() for t in T]),
            "shots_30s": per_t(shots_30),
            "seen_frac": per_t(seen.astype(float)) / np.maximum(per_t(np.ones(U * nT)), 1),
            "vision_frac": vis[:, s].mean(axis=(1, 2)),
            "elo_mean": np.full(nT, float(elo.get(tn, np.nan))),
        }
        for n in TEAM_GLOBALS:
            glob_names.append(f"{tn.lower()}_{n}")
            glob.append(vals[n])
    # economy: raw fields f1..f6 summed per team (meaning unknown; player->team via deploy match)
    eco, dep = g.get("economy"), g.get("deploys")
    pid_map = _player_id_map(dep, units[["net_id", "unit_type_id", "player"]], first)
    team_of_player = dict(zip(parts["player"], parts["team"]))
    if eco is not None and len(eco):
        eco = eco.copy()
        eco["team"] = eco["player_id"].map(pid_map).map(team_of_player)
        for tn in ("Alpha", "Bravo"):
            e = eco[eco["team"] == tn]
            for f in ("f1", "f2", "f3", "f4", "f5", "f6"):
                if f not in e:
                    continue
                per_p = []
                for _, pe in e.groupby("player_id"):
                    pe = pe.sort_values("t_s")
                    i = np.searchsorted(pe["t_s"].to_numpy(), T, "right") - 1
                    v = pe[f].to_numpy(float)
                    per_p.append(np.where(i >= 0, np.nan_to_num(v[np.clip(i, 0, None)]), 0))
                glob_names.append(f"{tn.lower()}_eco_{f}")
                glob.append(np.sum(per_p, axis=0) if per_p else np.zeros(nT))
    glob = np.stack(glob, axis=1).astype(np.float32)

    # ---- actions for imitation learning ---------------------------------------------------------
    acts = []
    pa = g["paths"]
    if pa is not None and len(pa):
        pa = pa[pa["net_id"].isin(key)].copy()
        pa["player"] = pa["net_id"].map(dict(zip(units["net_id"], units["player"])))
        for (t, pl), grp in pa.groupby(["t_s", "player"]):
            if t < T[0] or t > T[-1] + (T[1] - T[0] if len(T) > 1 else 0):
                continue
            acts.append({"fight_id": fid, "t_s": t, "snap_idx": int(np.searchsorted(T, t, "right") - 1),
                         "player_slot": slot_of.get(pl, -1), "team": team_of_player.get(pl),
                         "kind": "move", "n_units": len(grp), "unit_type_id": None,
                         "net_ids": " ".join(str(v) for v in grp["net_id"]),
                         "x": grp["end_x"].mean(), "z": grp["end_z"].mean(),
                         "spread_m": float(np.hypot(grp["end_x"] - grp["end_x"].mean(),
                                                    grp["end_z"] - grp["end_z"].mean()).max())})
    if dep is not None and len(dep):
        for r in dep.itertuples():
            pl = pid_map.get(r.player_id)
            acts.append({"fight_id": fid, "t_s": r.t_s, "snap_idx": int(np.searchsorted(T, r.t_s, "right") - 1),
                         "player_slot": slot_of.get(pl, -1), "team": team_of_player.get(pl),
                         "kind": "deploy", "n_units": 1, "unit_type_id": r.unit_type_id, "net_ids": "",
                         "x": r.x, "z": r.z, "spread_m": 0.0})
    acts = pd.DataFrame(acts)

    winner = match["winner_team"]
    out = {
        "times": T.astype(np.float32), "entity": ent, "entity_net_id": ids,
        "entity_features": np.array(ENTITY_FEATURES), "glob": glob, "glob_features": np.array(glob_names),
        "vision": np.packbits(vis, axis=-1), "vision_shape": np.array([Gz, Gx]),
        "cell_m": np.float32(cell),
        "label_winner": np.int8({"Alpha": 0, "Bravo": 1}.get(winner, -1)),
        "label_victory_level": np.int16(match["victory_level"]),
        "label_points": np.array([match["alpha_match_points"], match["bravo_match_points"]], np.int16),
        "duration_s": np.float32(match["duration_s"]),
        "map_name": np.array(match["map_name"]), "map_source": np.array(mp.source),
    }
    info = {"fight_id": fid, "map": match["map_name"], "map_source": mp.source, "T": nT, "N_max": N,
            "units": U, "winner": winner, "duration_s": match["duration_s"],
            "players_mapped": len(pid_map), "actions_move": int((acts["kind"] == "move").sum()) if len(acts) else 0,
            "actions_deploy": int((acts["kind"] == "deploy").sum()) if len(acts) else 0}
    return out, acts, info


TABLES = ["units", "positions", "removals", "transport", "headings", "unit_props", "ammo", "criticals",
          "target_assign", "paths", "shots", "deaths", "economy", "deploys"]


def split_tables(src: Path, cache: Path, names=None):
    """One pass over each big CSV, writing per-fight pickles: cache/<table>/<fight_id>.pkl.
    Lets later runs load one replay at a time (low memory, restartable)."""
    for n in names or TABLES:
        d = cache / n
        if (d / "_done").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        df = _read(src, n)
        if df is None:
            continue
        for fid, g in df.groupby("fight_id"):
            g.reset_index(drop=True).to_pickle(d / f"{fid}.pkl")
        (d / "_done").write_text("ok")
        print(f"  split {n}: {len(df)} rows", flush=True)


def load_fight(cache: Path, fid: int) -> dict:
    out = {}
    for n in TABLES:
        p = cache / n / f"{fid}.pkl"
        out[n] = pd.read_pickle(p) if p.exists() else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build state snapshots from ba_replay tables")
    ap.add_argument("tables", nargs="?", default="out/all", help="folder with ba_replay CSVs")
    ap.add_argument("-o", "--out", default="out/state")
    ap.add_argument("--maps", default="maps", help="folder with <Map>.npz from ba_state.mapbake")
    ap.add_argument("--game-dir", default=None, help="Broken Arrow install folder (nav grids, optional)")
    ap.add_argument("--dt", type=float, default=5.0, help="snapshot interval in seconds")
    ap.add_argument("--cell", type=float, default=75.0, help="coarse grid cell in metres")
    ap.add_argument("--vision-radius", type=float, default=2000.0, help="LOS radius in metres (assumption)")
    ap.add_argument("--fights", default="", help="comma-separated fight ids (default all)")
    ap.add_argument("--split-only", default=None, help="only build the per-fight table cache "
                    "(comma-separated table names, or 'all')")
    ap.add_argument("--skip-existing", action="store_true", help="skip replays whose .npz exists")
    a = ap.parse_args(argv)
    src, out = Path(a.tables), Path(a.out)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    want = {int(f) for f in a.fights.split(",") if f}
    cache = out / "_tables"
    if a.split_only:
        split_tables(src, cache, None if a.split_only == "all" else a.split_only.split(","))
        return
    split_tables(src, cache)
    matches = pd.read_csv(src / "matches.csv")
    parts_all = pd.read_csv(src / "participants.csv")
    map_cache, all_acts, index = {}, [], []
    for match in matches.to_dict("records"):
        fid = int(match["fight_id"])
        if want and fid not in want:
            continue
        if a.skip_existing and (out / f"{fid}.npz").exists():
            continue
        name = match["map_name"]
        try:
            if name not in map_cache:
                mp = load_map(name, a.maps, a.game_dir)
                arr, chans, ground, los = static_grid(mp, a.cell, a.vision_radius)
                np.savez_compressed(out / "maps" / f"{name}_c{int(a.cell)}.npz", static=arr,
                                    channels=np.array(chans), ground=ground, los_height=los,
                                    cell_m=np.float32(a.cell), size=np.array([mp.size_x, mp.size_z]),
                                    source=np.array(mp.source))
                map_cache[name] = (mp, Viewshed(ground, los, a.cell, a.vision_radius))
            mp, vs = map_cache[name]
        except FileNotFoundError as e:
            print(f"{fid}: skip, {e}")
            continue
        T = np.arange(0.0, float(match["duration_s"]) + 1e-6, a.dt)
        parts = parts_all[parts_all.fight_id == fid]
        tabs = load_fight(cache, fid)
        res, acts, info = featurize_fight(fid, T, tabs, match, parts, mp, vs, a.cell, a.vision_radius)
        np.savez_compressed(out / f"{fid}.npz", **res)
        all_acts.append(acts)
        index.append(info)
        print(json.dumps(info), flush=True)
    # append-merge so batched runs accumulate
    for name, rows in (("actions.csv", all_acts), ("index.csv", [pd.DataFrame(index)] if index else [])):
        if not rows:
            continue
        new = pd.concat(rows, ignore_index=True)
        p = out / name
        if p.exists():
            old = pd.read_csv(p)
            old = old[~old["fight_id"].isin(new["fight_id"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values(["fight_id"] + (["t_s"] if "t_s" in new else []), kind="stable").to_csv(p, index=False)


if __name__ == "__main__":
    main()
