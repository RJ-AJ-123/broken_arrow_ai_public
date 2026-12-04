"""Export Broken Arrow replays to tables.

    python -m ba_replay.cli                      # default game download folder -> ./out
    python -m ba_replay.cli path/to/replays -o out --format parquet
    python -m ba_replay.cli x.replay.zip --no-anonymize
    python -m ba_replay.cli --stream             # also decode unit positions / move paths

Writes matches / participants / units / deaths as CSV (default) or Parquet.
Player ids and names are replaced with salted hashes unless --no-anonymize.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .model import Anonymizer, default_replay_dir, load_replay
from .stream import decode_stream


def find_replays(inputs: list[str]) -> list[Path]:
    paths = [Path(p) for p in inputs] or [default_replay_dir()]
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(p.glob("*.replay.zip"))
        elif p.exists():
            out.append(p)
        else:
            print(f"not found: {p}", file=sys.stderr)
    return out


def write_table(rows: list[dict], path: Path, fmt: str) -> None:
    if fmt == "parquet":
        import pandas as pd  # needs pandas + pyarrow
        pd.DataFrame(rows).to_parquet(path.with_suffix(".parquet"), index=False)
        return
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="replay .zip files or folders (default: game download folder)")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: ./out)")
    ap.add_argument("--format", choices=["csv", "parquet"], default="csv")
    ap.add_argument("--no-anonymize", action="store_true", help="keep real player ids and names")
    ap.add_argument("--stream", action="store_true",
                    help="also decode stream/session.bin: positions, paths, headings, targets, removals (slow)")
    ap.add_argument("--salt", default="broken-arrow-ai", help="salt for player id hashing")
    a = ap.parse_args(argv)

    files = find_replays(a.inputs)
    if not files:
        print("no replays found", file=sys.stderr)
        return 1
    anon = Anonymizer(a.salt, enabled=not a.no_anonymize)
    tables: dict[str, list[dict]] = {"matches": [], "participants": [], "units": [], "deaths": []}
    if a.stream:
        for k in ("positions", "paths", "headings", "targets", "removals",
                      "unit_props", "shots", "criticals", "transport", "economy",
                      "ammo", "target_assign", "deploys"):
            tables[k] = []
    seen = set()
    for f in files:
        try:
            r = load_replay(f)
        except Exception as e:  # keep going on a bad file
            print(f"skip {f.name}: {e}", file=sys.stderr)
            continue
        if r.fight_id in seen:
            continue
        if a.stream:
            units = {int(k) for k in r.model["Details"].get("Units", {})}
            st = r.start_time
            death_rel = {int(nid): u["DeathTime"] - st
                         for p in r.model["Details"]["FightStatistic"]["Data"].values()
                         for nid, u in p.get("UnitData", {}).items() if u.get("DeathTime")}
            try:
                stream_tables, stats = decode_stream(f, r.fight_id, units, death_rel)
            except Exception as e:  # e.g. a zip that is still downloading
                print(f"skip {f.name}: stream decode failed: {e!r}", file=sys.stderr)
                continue
            for k, rows in stream_tables.items():
                tables[k] += rows
            print(f"   stream: {stats}")
        seen.add(r.fight_id)
        tables["matches"].append(r.match_row())
        tables["participants"] += r.participant_rows(anon)
        tables["units"] += r.unit_rows(anon)
        tables["deaths"] += r.death_rows(anon)
        print(f"ok {f.name}: fight {r.fight_id}, {len(r.players)} players, map {r.metadata.get('mapName')}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_table(rows, out / name, a.format)
        print(f"{name}: {len(rows)} rows")
    print(f"written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
