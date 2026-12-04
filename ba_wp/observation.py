"""TrueState -> Observation -> BeliefState features.

TrueState   : data.TrueState, the omniscient replay tables of one fight.
Observation : what one team can know, independent of time: public pre-match context, its own
              units and its own units' events. No enemy rows at all (there is no vision evidence
              in the replay, so enemy state is excluded by default). Kills made by own units are
              kept in a separate, explicitly experimental field (`kills_assumed`).
BeliefState : belief_features(obs, times) - for each t, a summary computed ONLY from observation
              rows with time <= t (no lookahead, no back-fill). Information age features record how
              old the last relevant observation is. No estimate of enemy state is made here.

Perspective is the team (5 players share allied unit information in-game). All players of a team
therefore give the same features; per-player private information (own economy) is not used
because its fields are not understood.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import TrueState

WINDOW_S = 60.0


@dataclass(frozen=True)
class Observation:
    fight_id: int
    team: str                    # "Alpha" / "Bravo"
    map_name: str
    own_rating_mean: float       # pre-match, own team only (ablation group own_rating)
    units: pd.DataFrame          # own units: net_id, cost, spawn_s
    losses: pd.DataFrame         # own unit deaths: t_s, net_id
    removals: pd.DataFrame       # own unit removals (death or refund): t_s, net_id
    hp: pd.DataFrame             # own unit hp records: t_s, net_id, hp
    shots: pd.DataFrame          # own shots: t_s
    kills_assumed: pd.DataFrame  # EXPERIMENTAL: kills by own units: t_s


def own_units(ts: TrueState, team: str) -> pd.DataFrame:
    u = ts.units
    u = u[u["team"] == team].copy()
    # transferred rows duplicate the original net_id; keep one row per unit ("own" first)
    u["_o"] = (u["source"] != "own").astype(int)
    u = u.sort_values(["net_id", "_o"]).drop_duplicates("net_id")
    return u[["net_id", "cost", "spawn_s"]].reset_index(drop=True)


def observe(ts: TrueState, team: str) -> Observation:
    """Restrict an omniscient fight to what `team` can know. Only allowed columns are copied."""
    if team not in ("Alpha", "Bravo"):
        raise ValueError(team)
    u = own_units(ts, team)
    own = set(u["net_id"].astype(np.int64))
    d = ts.deaths
    vic = d["victim_net_id"].isin(own)
    losses = d.loc[vic, ["t_s", "victim_net_id"]].rename(columns={"victim_net_id": "net_id"})
    killer_own = d["killer_net_id"].isin(own) & ~vic
    # one kill per victim (the death table can repeat an event); first time wins
    kills = (d.loc[killer_own, ["t_s", "victim_net_id"]].dropna(subset=["t_s"])
             .sort_values("t_s", kind="stable").drop_duplicates("victim_net_id")[["t_s"]])
    rem = ts.removals[ts.removals["net_id"].isin(own)][["t_s", "net_id"]]
    hp = ts.hp[ts.hp["net_id"].isin(own)][["t_s", "net_id", "hp"]]
    shots = ts.shots[ts.shots["shooter_net_id"].isin(own)][["t_s"]]
    p = ts.participants
    r = pd.to_numeric(p.loc[p["team"] == team, "old_rating"], errors="coerce")
    return Observation(
        fight_id=int(ts.fight_id), team=team, map_name=str(ts.match.get("map_name")),
        own_rating_mean=float(r.mean()) if r.notna().any() else float("nan"),
        units=u, losses=losses.reset_index(drop=True), removals=rem.reset_index(drop=True),
        hp=hp.reset_index(drop=True), shots=shots.reset_index(drop=True),
        kills_assumed=kills.reset_index(drop=True))


def _count_le(sorted_t: np.ndarray, t: float) -> int:
    return int(np.searchsorted(sorted_t, t, side="right"))


def belief_features(obs: Observation, times) -> pd.DataFrame:
    """One row per t in `times`, using only observation rows with time <= t."""
    times = np.asarray(times, float)
    u = obs.units
    ids = u["net_id"].to_numpy(np.int64)
    cost = pd.to_numeric(u["cost"], errors="coerce").fillna(0).to_numpy(float)
    spawn = pd.to_numeric(u["spawn_s"], errors="coerce").to_numpy(float)
    idx = {n: i for i, n in enumerate(ids)}

    # first loss time per unit (duplicates of the same death are collapsed)
    lo = obs.losses.dropna(subset=["t_s"])
    loss_first = lo.groupby("net_id")["t_s"].min()
    loss_t = np.full(len(ids), np.inf)
    for n, t in loss_first.items():
        if n in idx:
            loss_t[idx[n]] = t
    rm_first = obs.removals.dropna(subset=["t_s"]).groupby("net_id")["t_s"].min()
    rem_t = np.full(len(ids), np.inf)
    for n, t in rm_first.items():
        if n in idx:
            rem_t[idx[n]] = t
    end_t = np.fmin(loss_t, rem_t)          # life ends at the first of death / removal
    loss_sorted = np.sort(loss_t[np.isfinite(loss_t)])

    shots_t = np.sort(obs.shots["t_s"].dropna().to_numpy(float))
    kills_t = np.sort(obs.kills_assumed["t_s"].dropna().to_numpy(float))

    # hp per unit: sorted times / values; hit = strict decrease vs previous record of the SAME unit
    hp = obs.hp.dropna(subset=["t_s", "hp"]).sort_values(["net_id", "t_s"], kind="stable")
    hp_series = {n: (g["t_s"].to_numpy(float), g["hp"].to_numpy(float)) for n, g in hp.groupby("net_id")}
    hit_times = []
    for n, (tt, vv) in hp_series.items():
        dec = np.diff(vv) < 0
        hit_times.append(tt[1:][dec])
    hit_t = np.sort(np.concatenate(hit_times)) if hit_times else np.array([])

    rows = []
    for t in times:
        deployed = spawn <= t
        alive = deployed & ~(end_t <= t)
        lost = loss_t <= t
        # hp: as-of value (last record <= t) over first record, alive units with a record only
        hp_now = hp0 = 0.0
        n_hp = 0
        for i in np.flatnonzero(alive):
            s = hp_series.get(ids[i])
            if s is None:
                continue
            k = _count_le(s[0], t)
            if k == 0:
                continue
            hp_now += s[1][k - 1]
            hp0 += s[1][0]
            n_hp += 1
        n_loss = _count_le(loss_sorted, t)
        n_shot = _count_le(shots_t, t)
        rows.append({
            "elapsed_s": t,
            "own_n_deployed": int(deployed.sum()),
            "own_cost_deployed": float(cost[deployed].sum()),
            "own_n_alive": int(alive.sum()),
            "own_cost_alive": float(cost[alive].sum()),
            "own_n_lost": int(lost.sum()),
            "own_cost_lost": float(cost[lost].sum()),
            "own_lost_60s": n_loss - _count_le(loss_sorted, t - WINDOW_S),
            "own_hp_frac": hp_now / hp0 if n_hp and hp0 > 0 else np.nan,
            "own_shots_total": n_shot,
            "own_shots_60s": n_shot - _count_le(shots_t, t - WINDOW_S),
            "own_hits_taken_60s": _count_le(hit_t, t) - _count_le(hit_t, t - WINDOW_S),
            "since_own_loss_s": t - loss_sorted[n_loss - 1] if n_loss else np.nan,
            "since_own_shot_s": t - shots_t[n_shot - 1] if n_shot else np.nan,
            "kills_by_own": _count_le(kills_t, t),
            "kills_by_own_60s": _count_le(kills_t, t) - _count_le(kills_t, t - WINDOW_S),
        })
    df = pd.DataFrame(rows)
    df["side_bravo"] = int(obs.team == "Bravo")
    df["map"] = obs.map_name
    df["own_rating_mean"] = obs.own_rating_mean
    return df
