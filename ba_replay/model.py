"""Parse the JSON parts of a Broken Arrow .replay.zip (format v1, game 1.3.0).

Only the JSON files are parsed here (manifest, metadata, players, replay_model).
stream/session.bin and checkpoints/*.bin are not decoded yet.

Times: Unix seconds in the file are converted to seconds since
FightStatistic.StartTime (battle start), column suffix `_s`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

TEAM_NAMES = {0: "Alpha", 1: "Bravo"}
# WinnerTeam: 0 = Alpha, 1 = Bravo; 101 was seen with equal TeamMatchPoints -> draw (inferred)
DRAW_WINNER_CODE = 101
COUNTRY_NAMES = {1: "Russia", 2: "USA"}  # inferred from players.json vs replay_model


def default_replay_dir() -> Path:
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    return home / "AppData" / "LocalLow" / "SteelBalalaikaStudio" / "BrokenArrow" / "Downloads" / "Replays"


def _b64_bytes(s: str | None) -> list[int]:
    return list(base64.b64decode(s)) if s else []


class Anonymizer:
    """Maps player ids/names to stable salted hashes so datasets don't carry real identities."""

    def __init__(self, salt: str | None, enabled: bool = True):
        self.enabled = enabled
        self.salt = salt or ""

    def pid(self, player_id: int) -> str | int:
        if not self.enabled:
            return player_id
        return hashlib.sha256(f"{self.salt}:{player_id}".encode()).hexdigest()[:12]

    def name(self, player_id: int, name: str) -> str:
        return name if not self.enabled else f"p_{self.pid(player_id)}"


@dataclass
class Replay:
    path: Path
    manifest: dict
    metadata: dict
    players: list[dict]
    model: dict
    files: list[str] = field(default_factory=list)

    @property
    def fight_id(self) -> int:
        return self.metadata["fightId"]

    @property
    def start_time(self) -> int:
        return self.model["Details"]["FightStatistic"]["StartTime"]

    def _rel(self, t: int) -> int | None:
        return None if not t else t - self.start_time

    # ---------- tables ----------
    def match_row(self) -> dict:
        m, md = self.model, self.metadata
        fs = m["Details"]["FightStatistic"]
        tmp = _b64_bytes(m.get("TeamMatchPoints"))
        winner = m.get("WinnerTeam")
        return {
            "fight_id": self.fight_id,
            "client_version": m.get("ClientVersion"),
            "game_build": self.manifest.get("gameVersion"),
            "format_version": self.manifest.get("formatVersion"),
            "lobby_type": md.get("lobbyType"),
            "is_public": m.get("IsPublic"),
            "map_id": m.get("MapId"),
            "map_name": md.get("mapName"),
            "date_utc": m.get("Date"),
            "duration_s": m.get("Duration"),
            "battle_start_unix": fs.get("StartTime"),
            "battle_end_unix": fs.get("EndTime"),
            "end_match_reason": m.get("EndMatchReason"),
            "winner_team_code": winner,
            "winner_team": TEAM_NAMES.get(winner, "Draw" if winner == DRAW_WINNER_CODE else f"code_{winner}"),
            "victory_level": m.get("VictoryLevel"),
            "alpha_match_points": tmp[0] if len(tmp) > 0 else None,
            "bravo_match_points": tmp[1] if len(tmp) > 1 else None,
            "elo_low": m.get("EloLow"),
            "elo_high": m.get("EloHigh"),
            "objective_zones": fs.get("TotalObjectiveZonesCount"),
            "n_players": len(self.players),
            "n_units": len(m["Details"].get("Units", {})),
            "n_deaths": len(m["Details"].get("UnitDeaths", [])),
            "spectators": m.get("SpectatorsCount"),
        }

    def participant_rows(self, anon: Anonymizer) -> list[dict]:
        m = self.model
        fs_data = m["Details"]["FightStatistic"]["Data"]
        winner = m.get("WinnerTeam")
        rows = []
        for p in m["Summary"]["Participants"]:
            pid = p["Id"]
            st = fs_data.get(str(pid), {})
            team = p.get("TeamSide")
            specs = _b64_bytes(p.get("Specs"))
            row = {
                "fight_id": self.fight_id,
                "player": anon.pid(pid),
                "name": anon.name(pid, p.get("Name", "")),
                "team": TEAM_NAMES.get(team, team),
                "country": COUNTRY_NAMES.get(p.get("Country"), p.get("Country")),
                "is_bot": p.get("IsBot"),
                "won": None if winner not in TEAM_NAMES else (team == winner),
                "spec_1": specs[0] if len(specs) > 0 else None,
                "spec_2": specs[1] if len(specs) > 1 else None,
                "old_rating": p.get("OldRating"),
                "new_rating": p.get("NewRating"),
                "medals": ",".join(map(str, p.get("Medals") or [])),
                "deserter": st.get("Deserter"),
                "n_units_spawned": len(st.get("UnitData", {})),
                "n_units_transferred_in": len(st.get("TransferredUnits", {})),
            }
            for k, v in st.items():
                if isinstance(v, (int, float, bool)) and k not in ("Id", "TeamId", "OldRating", "NewRating", "Deserter"):
                    row[_snake(k)] = v
            rows.append(row)
        return rows

    def unit_rows(self, anon: Anonymizer) -> list[dict]:
        d = self.model["Details"]
        fs_data = d["FightStatistic"]["Data"]
        team_of = {int(pid): st.get("TeamId") for pid, st in fs_data.items()}
        rows = []
        for pid_s, st in fs_data.items():
            pid = int(pid_s)
            for src, units in (("own", st.get("UnitData", {})), ("transferred", st.get("TransferredUnits", {}))):
                for net_id, u in units.items():
                    rows.append({
                        "fight_id": self.fight_id,
                        "net_id": int(net_id),
                        "player": anon.pid(pid),
                        "team": TEAM_NAMES.get(team_of.get(pid), team_of.get(pid)),
                        "source": src,
                        "unit_type_id": u.get("Id"),
                        "option_ids": ",".join(map(str, u.get("OptionIds") or [])),
                        "cost": u.get("Cost"),
                        "spawn_s": self._rel(u.get("SpawnTime")),
                        "death_s": self._rel(u.get("DeathTime")),
                        "refunded": u.get("WasRefunded"),
                        "airdropped": u.get("WasAirdropped"),
                        "damage_dealt": u.get("TotalDamageDealt"),
                        "damage_received": u.get("TotalDamageReceived"),
                        "ff_damage_dealt": u.get("TotalDamageFriendlyFireDealt"),
                        "ff_damage_received": u.get("TotalDamageReceivedByFriendlyFire"),
                        "self_damage": u.get("TotalSelfDamageDealt"),
                        "supply_consumed": u.get("TotalSupplyPointsConsumed"),
                        "self_destruction": u.get("SelfDestruction"),
                        "buildings_destroyed": u.get("BuildingDestroyedCount"),
                        "kills": u.get("KilledCount"),
                    })
        return rows

    def death_rows(self, anon: Anonymizer) -> list[dict]:
        d = self.model["Details"]
        units = d.get("Units", {})
        fs_data = d["FightStatistic"]["Data"]
        team_of = {int(pid): st.get("TeamId") for pid, st in fs_data.items()}
        infos = d.get("UnitInfos", [])

        def owner(net_id):
            u = units.get(str(net_id))
            return u["ClientId"] if u else None

        def utype(net_id):
            u = units.get(str(net_id))
            if u and 0 <= u.get("InfoIndex", -1) < len(infos):
                return infos[u["InfoIndex"]].get("UnitId")
            return None

        rows = []
        for e in d.get("UnitDeaths", []):
            k, v = e.get("KillerNetId"), e.get("VictimNetId")
            ko, vo = owner(k), owner(v)
            rows.append({
                "fight_id": self.fight_id,
                "t_s": self._rel(e.get("Time")),
                "killer_net_id": k,
                "killer_type_id": utype(k),
                "killer_player": anon.pid(ko) if ko is not None else None,
                "killer_team": TEAM_NAMES.get(team_of.get(ko)) if ko is not None else None,
                "victim_net_id": v,
                "victim_type_id": utype(v),
                "victim_player": anon.pid(vo) if vo is not None else None,
                "victim_team": TEAM_NAMES.get(team_of.get(vo)) if vo is not None else None,
            })
        return rows


def _snake(name: str) -> str:
    out = []
    for i, c in enumerate(name):
        if c.isupper() and i and (not name[i - 1].isupper()):
            out.append("_")
        out.append(c.lower())
    return "".join(out)


def load_replay(path: str | os.PathLike) -> Replay:
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        fmt = manifest.get("formatVersion")
        if fmt != 1:
            print(f"warning: {path.name}: formatVersion={fmt}, parser was written for 1")
        md = json.loads(z.read(manifest.get("metadataPath", "metadata.json")))
        players = json.loads(z.read(manifest.get("playersPath", "players.json"))).get("players", [])
        model = json.loads(z.read(manifest.get("replayModelPath", "replay_model.json")))
        files = z.namelist()
    return Replay(path=path, manifest=manifest, metadata=md, players=players, model=model, files=files)
