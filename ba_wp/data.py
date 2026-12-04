"""Load the ba_replay CSV tables needed by the win-probability baseline, one fight at a time.

Only the columns listed in USECOLS are read; everything else (positions, paths, economy ...) is
not touched by the model. TrueState = the complete per-fight tables (server-omniscient).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

USECOLS = {
    "matches": ["fight_id", "map_name", "duration_s", "winner_team", "winner_team_code", "end_match_reason",
                "battle_start_unix", "client_version", "game_build", "format_version", "date_utc", "n_players"],
    "participants": ["fight_id", "player", "team", "old_rating", "deserter"],
    "units": ["fight_id", "net_id", "player", "team", "source", "unit_type_id", "cost", "spawn_s", "death_s"],
    "deaths": ["fight_id", "t_s", "killer_net_id", "victim_net_id"],
    "removals": ["fight_id", "t_s", "net_id"],
    "unit_props": ["fight_id", "t_s", "net_id", "prop", "value"],
    "shots": ["fight_id", "t_s", "shooter_net_id"],
}
EVENT_TABLES = ["deaths", "removals", "unit_props", "shots"]


def sha256_file(path: Path, n: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class TrueState:
    """All rows of one fight (omniscient). Feature code must go through observation.observe()."""
    fight_id: int
    match: dict
    participants: pd.DataFrame
    units: pd.DataFrame
    deaths: pd.DataFrame
    removals: pd.DataFrame
    hp: pd.DataFrame
    shots: pd.DataFrame


def _read_csv(path: Path, cols, fights=None) -> pd.DataFrame:
    parts = []
    for ch in pd.read_csv(path, usecols=lambda c: c in cols, chunksize=1_000_000, low_memory=False):
        if fights is not None:
            ch = ch[ch["fight_id"].isin(fights)]
        if "prop" in ch:
            ch = ch[ch["prop"] == "hp"]
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df[cols]


def load_tables(tables_dir, fights=None) -> dict[str, pd.DataFrame]:
    d = Path(tables_dir)
    return {name: _read_csv(d / f"{name}.csv", cols, fights) for name, cols in USECOLS.items()}


def input_hashes(tables_dir) -> dict[str, str]:
    d = Path(tables_dir)
    return {name: sha256_file(d / f"{name}.csv") for name in USECOLS if (d / f"{name}.csv").exists()}


def split_by_fight(tables: dict[str, pd.DataFrame]) -> dict[int, TrueState]:
    grouped = {name: dict(tuple(df.groupby("fight_id"))) for name, df in tables.items() if name != "matches"}
    out = {}
    for m in tables["matches"].to_dict("records"):
        fid = int(m["fight_id"])

        def g(name):
            df = grouped[name].get(fid)
            return (df if df is not None else tables[name].iloc[0:0]).reset_index(drop=True)

        hp = g("unit_props").rename(columns={"value": "hp"})[["fight_id", "t_s", "net_id", "hp"]]
        out[fid] = TrueState(fid, m, g("participants"), g("units"), g("deaths"), g("removals"), hp, g("shots"))
    return out
