"""Synthetic ba_replay-shaped tables for tests and smoke runs (NOT real data).

    python -m ba_wp.synth -o out/wp/synth_tables --fights 24 --seed 0

The winner is drawn from a planted signal: the team that loses fewer units tends to win.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAPS = ["Airbase", "Baltiisk", "Coast", "River"]


def make_fights(n_fights=24, seed=0, units_per_team=30, draw_every=0, dup_of=None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    T = {k: [] for k in ("matches", "participants", "units", "deaths", "removals", "unit_props", "shots")}
    nid = 1000
    for i in range(n_fights):
        fid = 5000 + i
        dur = int(rng.choice([600, 1200, 2700]) - rng.integers(0, 120))
        strength = {"Alpha": rng.normal(), "Bravo": rng.normal()}
        units = {}
        for team in ("Alpha", "Bravo"):
            for p in range(5):
                T["participants"].append({"fight_id": fid, "player": f"{team[0]}{i}_{p}", "team": team,
                                          "old_rating": 2000 + 100 * strength[team] + rng.normal(0, 50),
                                          "deserter": False, "won": None})
            for _ in range(units_per_team):
                nid += 1
                spawn = int(rng.uniform(-60, dur * 0.8))
                units[nid] = team
                T["units"].append({"fight_id": fid, "net_id": nid, "player": f"{team[0]}{i}_{rng.integers(5)}",
                                   "team": team, "source": "own", "unit_type_id": int(rng.integers(1, 40)),
                                   "cost": int(rng.choice([50, 100, 200, 400])), "spawn_s": spawn, "death_s": np.nan})
        ids = list(units)
        losses = {"Alpha": 0, "Bravo": 0}
        for u in ids:
            row = next(r for r in reversed(T["units"]) if r["net_id"] == u)
            team = units[u]
            enemy = "Bravo" if team == "Alpha" else "Alpha"
            hp0 = float(rng.choice([10, 14, 20]))
            t = float(row["spawn_s"]) + 2.0
            T["unit_props"].append({"fight_id": fid, "t_s": t, "net_id": u, "prop": "hp", "value": hp0})
            # weaker teams lose more units
            p_die = 1 / (1 + np.exp(-(strength[enemy] - strength[team]))) * 0.8
            hp = hp0
            for _ in range(int(rng.integers(0, 4))):
                t += float(rng.uniform(5, 120))
                if t >= dur:
                    break
                hp = max(hp - float(rng.uniform(1, 6)), 0.0)
                T["unit_props"].append({"fight_id": fid, "t_s": round(t, 3), "net_id": u, "prop": "hp", "value": hp})
                T["shots"].append({"fight_id": fid, "t_s": round(t - 0.5, 3), "shooter_net_id": u})
            if rng.random() < p_die and t + 5 < dur:
                td = int(t + rng.uniform(1, 30))
                if td < dur:
                    killers = [k for k in ids if units[k] == enemy]
                    T["deaths"].append({"fight_id": fid, "t_s": td, "killer_net_id": int(rng.choice(killers)),
                                        "victim_net_id": u})
                    T["removals"].append({"fight_id": fid, "t_s": td + 0.4, "net_id": u})
                    row["death_s"] = td
                    losses[team] += 1
        d = losses["Alpha"] - losses["Bravo"]
        if draw_every and i % draw_every == draw_every - 1:
            winner = "Draw"
        else:
            winner = "Bravo" if d + rng.normal(0, 2) > 0 else "Alpha"
        for r in T["participants"]:
            if r["fight_id"] == fid:
                r["won"] = None if winner == "Draw" else r["team"] == winner
        T["matches"].append({"fight_id": fid, "map_name": MAPS[i % len(MAPS)], "duration_s": dur,
                             "winner_team": winner, "winner_team_code": {"Alpha": 0, "Bravo": 1}.get(winner, 101),
                             "end_match_reason": 2 if dur >= 2600 else 3, "battle_start_unix": 1_800_000_000 + 10_000 * i,
                             "client_version": "1.3.0", "game_build": "synthetic", "format_version": 1,
                             "date_utc": "2026-12-01T00:00:00Z", "n_players": 10})
    out = {k: pd.DataFrame(v) for k, v in T.items()}
    if dup_of is not None:  # re-export one fight under a new id (same content) -> duplicate
        src_fid = 5000 + dup_of
        new_fid = 9000 + dup_of
        for k, df in out.items():
            extra = df[df.fight_id == src_fid].copy()
            extra["fight_id"] = new_fid
            out[k] = pd.concat([df, extra], ignore_index=True)
    return out


def write_tables(tables: dict[str, pd.DataFrame], out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, df in tables.items():
        df.to_csv(out / f"{k}.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out", default="out/wp/synth_tables")
    ap.add_argument("--fights", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(write_tables(make_fights(a.fights, a.seed, draw_every=8, dup_of=1), a.out))


if __name__ == "__main__":
    main()
