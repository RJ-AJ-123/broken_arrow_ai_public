"""Field dictionary, information permissions and the feature whitelist.

Every column of the ba_replay tables gets a permission class. Feature code may only read columns
whose class is allowed for the experiment mode, and only rows with time <= t.

Permission classes
  key              join keys (fight_id, net_id, t_s). Never a model input by itself.
  public_prematch  known to every player before the battle (map, own side).
  own_prematch     known to the observing team before the battle (own players' rating).
  own_realtime     own-team unit state / own-team events, known to the owner at the row's t_s.
  assumed_obs      EXPERIMENTAL: assumed observable without vision evidence (e.g. a kill made by
                   one's own unit). Only in explicitly labelled ablations.
  enemy_hidden     enemy state / events. Hidden without vision evidence; omniscient diagnostics only.
  unknown          meaning not established (economy f1..f6, prop2, ...). Excluded.
  post_match       only known after the battle (summary statistics, duration, ratings after).
  label            outcome. Never a feature.
  identity         player ids / names / file names / replay ids. Never a feature.

`time` says when the value is first available: "prematch", "t_s" (at the row's own time) or
"postmatch". "derived" columns are produced by the parser by inference; see `inferred`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

ALLOWED_RESTRICTED = {"key", "public_prematch", "own_prematch", "own_realtime"}
ALLOWED_EXPERIMENTAL = ALLOWED_RESTRICTED | {"assumed_obs"}
NEVER_FEATURE = {"label", "post_match", "identity", "unknown"}


@dataclass(frozen=True)
class Field:
    table: str
    column: str
    meaning: str
    source: str          # file / message in the replay that the parser read
    unit: str
    permission: str      # see module docstring; for unit/event tables: owner side decides own vs enemy
    time: str            # prematch | t_s | postmatch
    inferred: bool       # meaning inferred by reverse engineering (not a game-provided name)
    missing: str = ""    # known missing-value pattern


S_MODEL = "replay_model.json"
S_STREAM = "stream/session.bin"

_F = Field
FIELDS: list[Field] = [
    # ---------- matches (one row per replay) ----------
    _F("matches", "fight_id", "server match id", S_MODEL + " / metadata.json fightId", "id", "identity", "prematch", False),
    _F("matches", "client_version", "client version string", S_MODEL, "", "key", "prematch", False),
    _F("matches", "game_build", "game build stamp from manifest", "manifest.json gameVersion", "", "key", "prematch", False),
    _F("matches", "format_version", "replay format version", "manifest.json", "", "key", "prematch", False),
    _F("matches", "lobby_type", "lobby type (Rating)", "metadata.json", "", "public_prematch", "prematch", False),
    _F("matches", "is_public", "replay public flag", S_MODEL, "", "key", "prematch", False),
    _F("matches", "map_id", "map id", S_MODEL, "", "public_prematch", "prematch", False),
    _F("matches", "map_name", "map name", "metadata.json mapName", "", "public_prematch", "prematch", False),
    _F("matches", "date_utc", "match date", S_MODEL, "UTC", "identity", "prematch", False),
    _F("matches", "duration_s", "battle duration (final)", S_MODEL, "s", "post_match", "postmatch", False),
    _F("matches", "battle_start_unix", "FightStatistic.StartTime, origin of all *_s / t_s", S_MODEL, "unix s", "key", "prematch", False),
    _F("matches", "battle_end_unix", "FightStatistic.EndTime", S_MODEL, "unix s", "post_match", "postmatch", False),
    _F("matches", "end_match_reason", "end reason code (2 seen with 2700 s time limit, 3 early end; inferred)", S_MODEL, "code", "post_match", "postmatch", True),
    _F("matches", "winner_team_code", "0=Alpha 1=Bravo 101=draw (101 inferred)", S_MODEL, "code", "label", "postmatch", True),
    _F("matches", "winner_team", "Alpha / Bravo / Draw", S_MODEL, "", "label", "postmatch", True),
    _F("matches", "victory_level", "victory level", S_MODEL, "code", "label", "postmatch", False),
    _F("matches", "alpha_match_points", "final match points Alpha", S_MODEL + " TeamMatchPoints", "pts", "label", "postmatch", False),
    _F("matches", "bravo_match_points", "final match points Bravo", S_MODEL + " TeamMatchPoints", "pts", "label", "postmatch", False),
    _F("matches", "elo_low", "lowest player rating in match", S_MODEL, "elo", "enemy_hidden", "prematch", False,
       "covers both teams, so it leaks enemy rating"),
    _F("matches", "elo_high", "highest player rating in match", S_MODEL, "elo", "enemy_hidden", "prematch", False),
    _F("matches", "objective_zones", "number of objective zones", S_MODEL, "", "public_prematch", "prematch", False),
    _F("matches", "n_players", "player count", S_MODEL, "", "public_prematch", "prematch", False),
    _F("matches", "n_units", "units in the whole match", S_MODEL, "", "post_match", "postmatch", False),
    _F("matches", "n_deaths", "deaths in the whole match", S_MODEL, "", "post_match", "postmatch", False),
    _F("matches", "spectators", "spectator count", S_MODEL, "", "post_match", "postmatch", False),
    # ---------- participants ----------
    _F("participants", "player", "salted hash of player id", S_MODEL, "", "identity", "prematch", False),
    _F("participants", "name", "anonymised name", S_MODEL, "", "identity", "prematch", False),
    _F("participants", "team", "Alpha / Bravo", S_MODEL, "", "public_prematch", "prematch", False),
    _F("participants", "country", "1=Russia 2=USA (inferred)", S_MODEL, "", "public_prematch", "prematch", True),
    _F("participants", "is_bot", "bot flag", S_MODEL, "", "public_prematch", "prematch", False),
    _F("participants", "won", "player won", S_MODEL, "", "label", "postmatch", False),
    _F("participants", "spec_1", "specialisation 1 (no name table)", S_MODEL, "id", "own_prematch", "prematch", False,
       "enemy specs hidden"),
    _F("participants", "spec_2", "specialisation 2", S_MODEL, "id", "own_prematch", "prematch", False),
    _F("participants", "old_rating", "rating before match", S_MODEL, "elo", "own_prematch", "prematch", False,
       "own team only; whether enemy ratings are shown in the lobby is unverified"),
    _F("participants", "new_rating", "rating after match", S_MODEL, "elo", "post_match", "postmatch", False),
    _F("participants", "deserter", "left the match", S_MODEL, "", "post_match", "postmatch", False),
    _F("participants", "*", "all other numeric statistics (destruction, losses, damage, supply, exp ...)", S_MODEL,
       "", "post_match", "postmatch", False),
    # ---------- units ----------
    _F("units", "net_id", "network entity id of unit", S_MODEL, "id", "key", "t_s", False),
    _F("units", "player", "owner (hash)", S_MODEL, "", "identity", "t_s", False),
    _F("units", "team", "owner team", S_MODEL, "", "key", "t_s", False),
    _F("units", "source", "own / transferred (duplicate row of the same net_id)", S_MODEL, "", "key", "t_s", False),
    _F("units", "unit_type_id", "unit type id (no name table -> UNK, no invented attributes)", S_MODEL, "id", "own_realtime", "t_s", False),
    _F("units", "option_ids", "modification ids", S_MODEL, "id", "own_realtime", "t_s", False),
    _F("units", "cost", "unit cost", S_MODEL, "pts", "own_realtime", "t_s", False),
    _F("units", "spawn_s", "spawn time", S_MODEL + " SpawnTime", "s since battle start (integer)", "own_realtime", "t_s", False),
    _F("units", "death_s", "death time", S_MODEL + " DeathTime", "s since battle start (integer)", "own_realtime", "t_s", False,
       "empty when the unit survived or was refunded"),
    _F("units", "refunded", "unit was refunded", S_MODEL, "", "post_match", "postmatch", False),
    _F("units", "airdropped", "unit was airdropped", S_MODEL, "", "post_match", "postmatch", False),
    _F("units", "*", "damage_dealt/received, kills, supply_consumed ... (end-of-match totals)", S_MODEL, "", "post_match", "postmatch", False),
    # ---------- deaths ----------
    _F("deaths", "t_s", "kill time", S_MODEL + " UnitDeaths", "s (integer)", "key", "t_s", False),
    _F("deaths", "victim_net_id", "victim unit", S_MODEL, "id", "own_realtime", "t_s", False, "own-team victims only"),
    _F("deaths", "killer_net_id", "killer unit", S_MODEL, "id", "assumed_obs", "t_s", False,
       "own killer of enemy victim: assumed observable; enemy killer: enemy_hidden"),
    _F("deaths", "*_type_id/_player/_team", "denormalised unit info", S_MODEL, "", "key", "t_s", False),
    # ---------- stream tables ----------
    _F("positions", "x,y,z", "position; x,z horizontal metres, y height; sent only while moving", S_STREAM + " 0xD1 comp 31/10", "m", "own_realtime", "t_s", True,
       "gaps while static; forward fill within unit lifetime only"),
    _F("paths", "points,start_*,end_*,n_points", "pathfinding waypoint list (NOT a verified player command; see audit)", S_STREAM + " comp 120", "m", "own_realtime", "t_s", True),
    _F("headings", "heading_deg", "heading", S_STREAM + " comp 32", "deg", "own_realtime", "t_s", True),
    _F("targets", "x,y,z", "a target / destination point, meaning unconfirmed", S_STREAM + " comp 38", "m", "unknown", "t_s", True),
    _F("removals", "t_s", "entity removed (death or refund)", S_STREAM + " comp 255", "s", "own_realtime", "t_s", True),
    _F("unit_props", "hp", "hit points", S_STREAM + " 0xDD prop 1", "hp", "own_realtime", "t_s", True),
    _F("unit_props", "fuel,supply", "fuel / logistics supply (medium confidence)", S_STREAM + " 0xDD", "", "own_realtime", "t_s", True),
    _F("unit_props", "air_resource,prop2,prop*", "unknown properties", S_STREAM + " 0xDD", "", "unknown", "t_s", True),
    _F("shots", "shooter_net_id,weapon_id,ammo_left,shot_counter", "weapon fired", S_STREAM + " RPC 0x64", "", "own_realtime", "t_s", True,
       "own shooter only; target id of a shot reveals the enemy position -> excluded"),
    _F("shots", "target_net_id", "shot target", S_STREAM + " RPC 0x64", "id", "enemy_hidden", "t_s", True),
    _F("shots", "f1,f2", "unknown", S_STREAM, "", "unknown", "t_s", True),
    _F("criticals", "optics,mobility,targeting,loading", "subsystem damage", S_STREAM + " RPC 0x18", "", "own_realtime", "t_s", False),
    _F("transport", "event,carrier_net_id", "embark / disembark (inferred)", S_STREAM + " RPC 0x33/0x32", "", "own_realtime", "t_s", True),
    _F("economy", "player_id,f1..f6", "per-player snapshot every 5 s, field meaning unknown, raw player id", S_STREAM + " 0x00 0x78", "", "unknown", "t_s", True),
    _F("ammo", "weapon_id,ammo,source", "ammo stock / loadout", S_STREAM + " entity 0 comp 181/182", "rounds", "own_realtime", "t_s", True),
    _F("target_assign", "event,slot,target_net_id", "attack target set/clear", S_STREAM + " comp 100", "", "own_realtime", "t_s", True,
       "target_net_id reveals the enemy unit -> enemy_hidden"),
    _F("deploys", "player_id,unit_type_id,option_ids,x,y,z", "deployment order (GhostRoot); raw player id", S_STREAM + " 0xD2", "", "own_realtime", "t_s", True,
       "player_id is the raw (not anonymised) id -> identity"),
]

# ---------------- feature whitelist ----------------
# Feature groups for the win-probability model. Each feature lists the permission it relies on
# and the source columns. Restricted (main) mode may only use groups whose permissions are in
# ALLOWED_RESTRICTED. `assumed_obs` groups are ablations only and are reported separately.


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    permission: str
    sources: str
    available: str
    note: str = ""


FEATURES: list[Feature] = [
    Feature("elapsed_s", "time", "public_prematch", "snapshot time t", "t", "battle clock is visible to all players"),
    Feature("side_bravo", "context", "public_prematch", "participants.team", "prematch"),
    Feature("map", "context", "public_prematch", "matches.map_name", "prematch", "categorical, vocab fit on train fold, unseen -> UNK"),
    Feature("own_n_deployed", "own_force", "own_realtime", "units.spawn_s", "t_s"),
    Feature("own_cost_deployed", "own_force", "own_realtime", "units.spawn_s, units.cost", "t_s"),
    Feature("own_n_alive", "own_force", "own_realtime", "units.spawn_s, removals.t_s, deaths.t_s", "t_s"),
    Feature("own_cost_alive", "own_force", "own_realtime", "as above + units.cost", "t_s"),
    Feature("own_n_lost", "own_force", "own_realtime", "deaths (own victim)", "t_s"),
    Feature("own_cost_lost", "own_force", "own_realtime", "deaths (own victim) + units.cost", "t_s"),
    Feature("own_lost_60s", "own_force", "own_realtime", "deaths (own victim) in (t-60, t]", "t_s"),
    Feature("own_hp_frac", "own_force", "own_realtime", "unit_props.hp (as-of t / first hp), alive own units", "t_s",
            "NaN when no alive own unit has an hp record"),
    Feature("own_shots_total", "own_activity", "own_realtime", "shots (own shooter)", "t_s"),
    Feature("own_shots_60s", "own_activity", "own_realtime", "shots (own shooter) in (t-60, t]", "t_s"),
    Feature("own_hits_taken_60s", "own_activity", "own_realtime", "unit_props.hp decreases of own units in (t-60, t]", "t_s"),
    Feature("since_own_loss_s", "own_activity", "own_realtime", "t - last own loss", "t_s", "information age; NaN before first loss"),
    Feature("since_own_shot_s", "own_activity", "own_realtime", "t - last own shot", "t_s", "information age; NaN before first shot"),
    Feature("kills_by_own", "kills_assumed", "assumed_obs", "deaths (own killer, enemy victim)", "t_s",
            "EXPERIMENTAL score-like feature: assumes the owner learns of the kill at its time"),
    Feature("kills_by_own_60s", "kills_assumed", "assumed_obs", "as above in (t-60, t]", "t_s", "EXPERIMENTAL"),
    Feature("own_rating_mean", "own_rating", "own_prematch", "participants.old_rating (own team)", "prematch",
            "pre-match; own team only"),
]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}
GROUPS = sorted({f.group for f in FEATURES})
CATEGORICAL = {"map"}

# Never allowed as features, whatever the config says (labels, post-match, identity).
FORBIDDEN_NAMES = {
    "winner_team", "winner_team_code", "victory_level", "alpha_match_points", "bravo_match_points",
    "duration_s", "battle_end_unix", "end_match_reason", "n_units", "n_deaths", "won", "new_rating",
    "deserter", "player", "name", "fight_id", "match_id", "replay_sha256", "file", "date_utc", "y", "label",
    "elo_low", "elo_high",
}


def features_for(groups: list[str], allowed_permissions: set[str]) -> list[str]:
    """Names of the whitelisted features in `groups`; raises if a group needs a disallowed permission."""
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}")
    out = []
    for f in FEATURES:
        if f.group not in groups:
            continue
        if f.permission not in allowed_permissions:
            raise PermissionError(f"feature {f.name} (group {f.group}) needs permission {f.permission!r}, "
                                  f"not allowed here ({sorted(allowed_permissions)})")
        out.append(f.name)
    return out


def check_feature_names(names) -> None:
    """Raise if any model input is forbidden or not whitelisted."""
    bad = [n for n in names if n in FORBIDDEN_NAMES]
    if bad:
        raise PermissionError(f"forbidden columns in features: {bad}")
    unlisted = [n for n in names if n not in FEATURE_BY_NAME]
    if unlisted:
        raise PermissionError(f"columns not in the feature whitelist: {unlisted}")


def field_rows() -> list[dict]:
    return [asdict(f) for f in FIELDS]


def feature_rows() -> list[dict]:
    return [asdict(f) for f in FEATURES]
