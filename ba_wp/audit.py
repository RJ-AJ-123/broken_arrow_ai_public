"""Stage 0 data audit. Reads replay zips (metadata only) and ba_replay CSV tables; writes reports.

    python -m ba_wp.audit --tables out/all --replays data/replays --exports out/all out/elo1900 out -o out/wp/audit

Outputs (all in -o):
  replay_inventory.csv   one row per replay zip: sha256, fight id, map, versions, label, in tables?
  table_inventory.csv    rows / fights / columns per table, per export folder
  field_profile.csv      missing rate and range per column of the main tables
  match_labels.csv       label status, end reason, deserters, label consistency checks
  time_alignment.csv     stream removals vs replay_model death times per fight
  path_audit.json        evidence on whether `paths` are commands, pathfinding results or tracks
  field_dictionary.csv   ba_wp.fields.FIELDS (meaning, source, permission, availability)
  feature_whitelist.csv  ba_wp.fields.FEATURES
  audit_summary.json     the numbers above in one place + input hashes
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import fields
from .data import sha256_file

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


def replay_inventory(dirs) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.replay.zip")):
            r = {"dir": str(d), "file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            try:
                with zipfile.ZipFile(p) as z:
                    names = set(z.namelist())
                    man = json.loads(z.read("manifest.json"))
                    md = json.loads(z.read(man.get("metadataPath", "metadata.json")))
                    rm = json.loads(z.read(man.get("replayModelPath", "replay_model.json")))
                fs = rm.get("Details", {}).get("FightStatistic", {})
                r.update(fight_id=md.get("fightId"), map_name=md.get("mapName"), game_version=man.get("gameVersion"),
                         format_version=man.get("formatVersion"), client_version=rm.get("ClientVersion"),
                         winner_team_code=rm.get("WinnerTeam"), end_match_reason=rm.get("EndMatchReason"),
                         duration_s=rm.get("Duration"), battle_start_unix=fs.get("StartTime"),
                         has_session_bin="stream/session.bin" in names,
                         n_checkpoints=sum(1 for n in names if n.startswith("checkpoints/")), error="")
            except Exception as e:
                r["error"] = repr(e)[:200]
            rows.append(r)
    return pd.DataFrame(rows)


def count_rows(path: Path) -> tuple[int, int, list[str]]:
    n, fights = 0, set()
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd)
        fi = header.index("fight_id") if "fight_id" in header else None
        for row in rd:
            n += 1
            if fi is not None:
                fights.add(row[fi])
    return n, len(fights), header


def table_inventory(export_dirs) -> pd.DataFrame:
    rows = []
    for d in export_dirs:
        for p in sorted(Path(d).glob("*.csv")):
            n, nf, header = count_rows(p)
            rows.append({"export": str(d), "table": p.stem, "rows": n, "fights": nf, "bytes": p.stat().st_size,
                         "sha256": sha256_file(p), "columns": ",".join(header)})
    return pd.DataFrame(rows)


def field_profile(tables_dir: Path, skip=("positions", "paths", "headings", "unit_props", "target_assign", "ammo")):
    rows = []
    for p in sorted(tables_dir.glob("*.csv")):
        big = p.stem in skip
        df = pd.read_csv(p, nrows=300_000 if big else None, low_memory=False)
        for c in df.columns:
            s = df[c]
            num = pd.to_numeric(s, errors="coerce")
            rows.append({"table": p.stem, "column": c, "rows_profiled": len(s), "sampled": big,
                         "missing_frac": round(float(s.isna().mean()), 4), "n_unique": int(s.nunique()),
                         "min": float(num.min()) if num.notna().any() else None,
                         "max": float(num.max()) if num.notna().any() else None})
    return pd.DataFrame(rows)


def match_labels(tables_dir: Path) -> pd.DataFrame:
    m = pd.read_csv(tables_dir / "matches.csv")
    p = pd.read_csv(tables_dir / "participants.csv")
    out = []
    for r in m.to_dict("records"):
        pp = p[p.fight_id == r["fight_id"]]
        w = r["winner_team"]
        status = "ok" if w in ("Alpha", "Bravo") else ("draw" if w == "Draw" else "unknown")
        won = pp.groupby("team")["won"].agg(lambda s: set(s.dropna().astype(bool)))
        consistent = (status != "ok") or (won.get(w) == {True} and won.get("Bravo" if w == "Alpha" else "Alpha") == {False})
        pts_a, pts_b = r["alpha_match_points"], r["bravo_match_points"]
        out.append({"fight_id": r["fight_id"], "map_name": r["map_name"], "winner_team": w,
                    "winner_team_code": r["winner_team_code"], "label_status": status,
                    "participants_won_consistent": bool(consistent),
                    "end_match_reason": r["end_match_reason"], "victory_level": r["victory_level"],
                    "duration_s": r["duration_s"], "time_limit_reached": r["duration_s"] >= 2700,
                    "alpha_points": pts_a, "bravo_points": pts_b,
                    "points_agree_with_winner": (status != "ok") or (pts_a == pts_b) or ((pts_a > pts_b) == (w == "Alpha")),
                    "n_players": len(pp), "n_deserters": int(pp["deserter"].fillna(False).astype(bool).sum()),
                    "teams": ",".join(f"{k}:{v}" for k, v in pp.team.value_counts().sort_index().items())})
    return pd.DataFrame(out)


def time_alignment(tables_dir: Path) -> pd.DataFrame:
    u = pd.read_csv(tables_dir / "units.csv", usecols=["fight_id", "net_id", "death_s"]).dropna()
    u = u.drop_duplicates(["fight_id", "net_id"])
    rm = pd.read_csv(tables_dir / "removals.csv")
    m = u.merge(rm, on=["fight_id", "net_id"], how="left")
    m["resid"] = m["t_s"] - m["death_s"]
    rows = []
    for fid, g in m.groupby("fight_id"):
        r = g["resid"].dropna()
        rows.append({"fight_id": fid, "deaths": len(g), "with_removal": len(r),
                     "median_s": round(float(r.median()), 3) if len(r) else None,
                     "abs_p50_s": round(float(r.abs().median()), 3) if len(r) else None,
                     "abs_p90_s": round(float(r.abs().quantile(.9)), 3) if len(r) else None,
                     "frac_abs_le_1s": round(float((r.abs() <= 1).mean()), 3) if len(r) else None})
    return pd.DataFrame(rows)


def path_audit(tables_dir: Path, n_pos_fights: int = 4) -> dict:
    cols = ["fight_id", "t_s", "net_id", "n_points", "start_x", "start_z", "end_x", "end_z", "points"]
    pa = pd.concat(pd.read_csv(tables_dir / "paths.csv", usecols=cols, chunksize=500_000), ignore_index=True)
    pa = pa.sort_values(["fight_id", "net_id", "t_s"], kind="stable").reset_index(drop=True)
    same_unit = pa["net_id"].eq(pa["net_id"].shift()) & pa["fight_id"].eq(pa["fight_id"].shift())
    dt = pa["t_s"].diff().where(same_unit)
    dend = np.hypot(pa["end_x"].diff(), pa["end_z"].diff()).where(same_unit)
    near10 = dt.between(9.5, 10.5)
    res = {"rows": int(len(pa)), "fights": int(pa.fight_id.nunique()), "units": int(pa.groupby(["fight_id", "net_id"]).ngroups)}
    res["dt_same_unit_quantiles_s"] = {str(q): round(float(dt.quantile(q)), 2) for q in (.1, .25, .5, .75, .9)}
    res["frac_updates_dt_9.5_10.5s"] = round(float(near10.mean()), 3)
    res["frac_updates_dt_le_1s"] = round(float((dt <= 1).sum() / dt.notna().sum()), 3)
    res["frac_updates_same_destination_lt1m"] = round(float((dend < 1).sum() / dend.notna().sum()), 3)
    res["frac_10s_updates_same_destination_lt1m"] = round(float((dend[near10] < 1).mean()), 3)
    # sharing: same waypoint list for >1 unit, and same list at the same stream tick
    g = pa.groupby(["fight_id", "points"])
    shared = g["net_id"].transform("nunique") > 1
    res["frac_rows_path_shared_by_other_unit"] = round(float(shared.mean()), 3)
    tick = pa.groupby(["fight_id", "t_s", "points"])["net_id"].transform("nunique") > 1
    res["frac_rows_path_shared_same_tick"] = round(float(tick.mean()), 3)
    span = g["t_s"].agg(lambda s: s.max() - s.min())[g["net_id"].nunique() > 1]
    res["shared_path_time_span_s_quantiles"] = {str(q): round(float(span.quantile(q)), 1) for q in (.5, .9)}
    # waypoint spacing (sample)
    seg = []
    for s in pa["points"].sample(min(5000, len(pa)), random_state=0):
        pts = np.asarray(json.loads(s), float)
        if len(pts) > 1:
            seg.append(np.hypot(*np.diff(pts, axis=0).T))
    seg = np.concatenate(seg) if seg else np.array([np.nan])
    res["waypoint_spacing_m_quantiles"] = {str(q): round(float(np.quantile(seg, q)), 1) for q in (.1, .5, .9)}
    res["n_points_quantiles"] = {str(q): float(pa["n_points"].quantile(q)) for q in (.1, .5, .9)}
    # start point vs. the unit's own latest position (few fights: positions.csv is large)
    fids = sorted(pa.fight_id.unique())[:n_pos_fights]
    pos = pd.concat([c[c.fight_id.isin(fids)] for c in pd.read_csv(tables_dir / "positions.csv", chunksize=2_000_000)])
    sub = pa[pa.fight_id.isin(fids)]
    mm = pd.merge_asof(sub.sort_values("t_s"), pos.rename(columns={"t_s": "t_pos"})[["fight_id", "net_id", "t_pos", "x", "z"]]
                       .sort_values("t_pos"), left_on="t_s", right_on="t_pos", by=["fight_id", "net_id"], direction="backward")
    d0 = np.hypot(mm["start_x"] - mm["x"], mm["start_z"] - mm["z"])
    res["position_check_fights"] = [int(f) for f in fids]
    res["start_to_latest_position_m_quantiles"] = {str(q): round(float(d0.quantile(q)), 1) for q in (.1, .5, .9, .99)}
    res["position_age_at_path_s_quantiles"] = {str(q): round(float((mm["t_s"] - mm["t_pos"]).quantile(q)), 2) for q in (.5, .9)}
    # movement after a path: first position update after t (alignment of path vs execution)
    nxt = pd.merge_asof(sub.sort_values("t_s"), pos.rename(columns={"t_s": "t_next"})[["fight_id", "net_id", "t_next"]]
                        .sort_values("t_next"), left_on="t_s", right_on="t_next", by=["fight_id", "net_id"],
                        direction="forward", allow_exact_matches=False)
    lag = nxt["t_next"] - nxt["t_s"]
    res["next_position_update_after_path_s_quantiles"] = {str(q): round(float(lag.quantile(q)), 2) for q in (.5, .9)}
    res["interpretation"] = (
        "Waypoints ~20 m apart and re-sent every ~10 s while a unit moves, usually starting on the previous path: "
        "this is the server's pathfinding / execution state (a rolling route), not a raw player command. "
        "A player order can only be guessed from destination changes and simultaneous same-destination updates; "
        "that inference is unverified (no ground-truth command log), so paths are NOT used as command labels.")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="out/all")
    ap.add_argument("--replays", nargs="*", default=["data/replays"])
    ap.add_argument("--exports", nargs="*", default=None, help="export folders to inventory (default: --tables)")
    ap.add_argument("--parser-dir", default="ba_replay")
    ap.add_argument("-o", "--out", default="out/wp/audit")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(a.tables)
    summary = {"tables_dir": str(tdir)}

    print("replays ...", flush=True)
    inv = replay_inventory([d for d in a.replays if Path(d).exists()])
    tm = pd.read_csv(tdir / "matches.csv")
    if len(inv):
        inv["in_tables"] = inv["fight_id"].isin(tm.fight_id)
    inv.to_csv(out / "replay_inventory.csv", index=False)
    summary["replays"] = {
        "files": int(len(inv)), "errors": int((inv.get("error", pd.Series(dtype=str)) != "").sum()) if len(inv) else 0,
        "distinct_fight_ids": int(inv["fight_id"].nunique()) if len(inv) else 0,
        "duplicate_sha256": int(inv["sha256"].duplicated().sum()) if len(inv) else 0,
        "duplicate_fight_id": int(inv["fight_id"].duplicated().sum()) if len(inv) else 0,
        "not_in_tables": sorted(int(f) for f in inv.loc[~inv["in_tables"], "fight_id"].dropna()) if len(inv) else [],
        "tables_fights_without_replay_file": sorted(int(f) for f in set(tm.fight_id) - set(inv.get("fight_id", []))),
        "winner_code_counts": {str(k): int(v) for k, v in inv["winner_team_code"].value_counts().items()} if len(inv) else {},
        "game_versions": sorted(inv["game_version"].dropna().astype(str).unique().tolist()) if len(inv) else [],
    }
    summary["parser_sources_sha256"] = {p.name: sha256_file(p) for p in sorted(Path(a.parser_dir).glob("*.py"))}

    print("tables ...", flush=True)
    ti = table_inventory(a.exports or [tdir])
    ti.to_csv(out / "table_inventory.csv", index=False)
    summary["tables"] = {f"{r.export}/{r.table}": {"rows": int(r.rows), "fights": int(r.fights)} for r in ti.itertuples()}
    # duplicates inside the main export: same fight id twice, and same content fingerprint
    summary["matches_duplicate_fight_id"] = int(tm.fight_id.duplicated().sum())
    summary["matches_duplicate_content"] = int(tm.duplicated(["map_name", "battle_start_unix", "duration_s"]).sum())
    exports = {}
    for d in (a.exports or []):
        p = Path(d) / "matches.csv"
        if p.exists():
            exports[d] = sorted(int(f) for f in pd.read_csv(p).fight_id)
    summary["export_fight_overlap"] = {d: {"fights": len(v), "also_in_main": len(set(v) & set(tm.fight_id))}
                                       for d, v in exports.items()}
    u = pd.read_csv(tdir / "units.csv", usecols=["fight_id", "net_id", "source", "unit_type_id"])
    summary["units"] = {"rows": int(len(u)), "distinct_units": int(u.drop_duplicates(["fight_id", "net_id"]).shape[0]),
                        "transferred_duplicate_rows": int((u.source == "transferred").sum()),
                        "distinct_unit_type_ids": int(u.unit_type_id.nunique()),
                        "unit_type_name_table": "none (types kept as ids; unseen -> UNK)"}

    print("profile ...", flush=True)
    field_profile(tdir).to_csv(out / "field_profile.csv", index=False)
    print("labels ...", flush=True)
    lab = match_labels(tdir)
    lab.to_csv(out / "match_labels.csv", index=False)
    summary["labels"] = {"status": lab.label_status.value_counts().to_dict(),
                         "winner": lab.winner_team.value_counts().to_dict(),
                         "participants_won_inconsistent": int((~lab.participants_won_consistent).sum()),
                         "points_disagree_with_winner": lab.loc[~lab.points_agree_with_winner, "fight_id"].tolist(),
                         "fights_with_deserters": int((lab.n_deserters > 0).sum()),
                         "time_limit_reached": int(lab.time_limit_reached.sum()),
                         "end_reason_counts": {str(k): int(v) for k, v in lab.end_match_reason.value_counts().items()}}
    print("time alignment ...", flush=True)
    ta = time_alignment(tdir)
    ta.to_csv(out / "time_alignment.csv", index=False)
    summary["time_alignment"] = {"fights": int(len(ta)),
                                 "median_abs_p50_s": float(ta.abs_p50_s.median()),
                                 "worst_abs_p90_s": float(ta.abs_p90_s.max()),
                                 "min_frac_abs_le_1s": float(ta.frac_abs_le_1s.min())}
    print("paths ...", flush=True)
    summary["paths"] = path_audit(tdir)
    (out / "path_audit.json").write_text(json.dumps(summary["paths"], indent=1), encoding="utf-8")
    pd.DataFrame(fields.field_rows()).to_csv(out / "field_dictionary.csv", index=False)
    pd.DataFrame(fields.feature_rows()).to_csv(out / "feature_whitelist.csv", index=False)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
