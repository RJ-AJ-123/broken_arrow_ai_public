"""Grouped cross-validation, evaluation and artifact export for the win-probability baseline.

    python -m ba_wp.train --config configs/wp/main.json
    python -m ba_wp.train --config configs/wp/synthetic.json      # synthetic smoke run

Order of operations: fights -> duplicate groups -> folds (manifest) -> snapshots -> per fold:
fit preprocessing + model on train-fold rows only -> predict held-out fold.
Hyper-parameters are fixed in the config (no tuning on held-out folds). All results are exploratory
(no frozen test set yet).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, fields
from .data import input_hashes, load_tables, sha256_file, split_by_fight
from .dataset import attach_labels, build, label_of, match_weights
from .metrics import bootstrap, match_equal, per_fight
from .models import Pipeline, Preprocessor, make_model
from .split import duplicate_groups, fingerprint, fold_of, make_manifest

TIME_BUCKETS = [(0, 300), (300, 600), (600, 1200), (1200, 1800), (1800, 2700)]


def _hash_df(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values.tobytes()).hexdigest()


def replay_records(replay_dirs, fights) -> pd.DataFrame:
    """fight_id, replay_sha256, file for every replay zip found (only metadata.json is read)."""
    import zipfile
    rows = []
    for d in replay_dirs or []:
        for p in sorted(Path(d).glob("*.replay.zip")):
            try:
                with zipfile.ZipFile(p) as z:
                    fid = int(json.loads(z.read("metadata.json"))["fightId"])
            except Exception as e:  # incomplete download etc.
                rows.append({"fight_id": None, "replay_sha256": None, "file": p.name, "error": repr(e)[:120]})
                continue
            rows.append({"fight_id": fid, "replay_sha256": sha256_file(p), "file": p.name, "error": ""})
    df = pd.DataFrame(rows, columns=["fight_id", "replay_sha256", "file", "error"])
    return df[df["fight_id"].isin(fights)] if len(df) else df


def feature_set(cfg_groups, mode):
    allowed = fields.ALLOWED_EXPERIMENTAL if mode == "restricted_experimental" else fields.ALLOWED_RESTRICTED
    if mode == "omniscient_diagnostic":
        raise NotImplementedError("omniscient diagnostics are not implemented in this stage")
    names = fields.features_for(cfg_groups, allowed)
    fields.check_feature_names(names)
    return names


def cross_validate(X, y, w, meta, folds, names, model_cfg, min_count):
    numeric = [n for n in names if n not in fields.CATEGORICAL]
    categorical = [n for n in names if n in fields.CATEGORICAL]
    pred = meta.copy()
    pred["y"] = y
    pred["fold"] = folds
    fold_info = []
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        info = {"fold": int(k), "train_fights": int(meta.loc[tr, "fight_id"].nunique()),
                "test_fights": int(meta.loc[te, "fight_id"].nunique()),
                "train_snapshots": int(tr.sum()), "test_snapshots": int(te.sum())}
        for kind, params in model_cfg.items():
            pipe = Pipeline(Preprocessor(numeric, categorical, min_count), make_model(kind, params))
            pipe.fit(X.loc[tr, names], y[tr], w[tr])
            pred.loc[te, f"p_{kind}"] = pipe.predict_proba(X.loc[te, names])
            if kind == "constant":
                info["constant_p"] = pipe.model.p
        fold_info.append(info)
    return pred, fold_info


def evaluate(pred, kinds, boot_cfg):
    pcols = [f"p_{k}" for k in kinds]
    overall = {k: match_equal(pred, f"p_{k}") for k in kinds}
    by_fold = []
    for f, g in pred.groupby("fold"):
        r = {"fold": int(f), "fights": int(g["fight_id"].nunique()), "snapshots": len(g),
             "fight_label_alpha_wins": int(g[(g.view_team == "Alpha")].groupby("fight_id")["y"].first().sum())}
        for k in kinds:
            r[k] = match_equal(g, f"p_{k}")
        by_fold.append(r)
    by_time = []
    for lo, hi in TIME_BUCKETS:
        g = pred[(pred.t_s >= lo) & (pred.t_s < hi)]
        by_time.append({"bucket_s": [lo, hi], **{k: match_equal(g, f"p_{k}") for k in kinds}})
    per = per_fight(pred, pcols)
    ll = [f"{c}_log_loss" for c in pcols]
    br = [f"{c}_brier" for c in pcols]
    boot = {}
    if boot_cfg.get("n", 0) and "constant" in kinds:
        boot = {"log_loss": bootstrap(per, ll, boot_cfg["n"], boot_cfg["seed"], ref="p_constant_log_loss"),
                "brier": bootstrap(per, br, boot_cfg["n"], boot_cfg["seed"], ref="p_constant_brier")}
    return {"overall": overall, "by_fold": by_fold, "by_elapsed_time": by_time, "bootstrap_by_fight": boot}, per


def versions():
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "ba_wp": __version__}


def run(cfg: dict, cfg_path: str | None = None) -> dict:
    t0 = time.time()
    out = Path(cfg["out_dir"]) / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(cfg["tables_dir"], cfg.get("fights") or None)
    fights = split_by_fight(tables)
    if not fights:
        raise ValueError("no fights loaded")

    # ---- groups + folds BEFORE snapshots ----
    recs = replay_records(cfg.get("replay_dirs"), set(fights))
    fp = pd.DataFrame([{"fight_id": f, "fingerprint": fingerprint(ts.match)} for f, ts in fights.items()])
    allrec = pd.concat([fp, recs[["fight_id", "replay_sha256"]]], ignore_index=True) if len(recs) else fp
    groups = duplicate_groups(allrec)
    status = {f: label_of(ts.match) for f, ts in fights.items()}
    # duplicates: the whole group shares a fold; only its representative (smallest id) is used
    rep = dict(zip(groups.fight_id, groups.group_id))
    dup_dropped = sorted(f for f in fights if rep.get(f, f) != f)
    labelled = [f for f, (s, _) in status.items() if s == "ok" and f not in dup_dropped]
    strat = {f: status[f][1] for f in labelled}
    for f in dup_dropped:
        if status[f][0] == "ok":
            strat[f] = status[f][1]
    keep = [f for f, (s, _) in status.items() if s == "ok"]
    manifest = make_manifest(groups[groups.fight_id.isin(keep)], strat, cfg["split"]["k_max"], cfg["split"]["seed"])
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    # ---- snapshots (features) and labels, joined only here ----
    sc = cfg["snapshot"]
    X, meta, labels, fstatus = build({f: fights[f] for f in labelled}, sc["dt_s"], sc["t_min_s"])
    fstatus_all = pd.DataFrame([{"fight_id": f, "label_status": s, "winner_team": fights[f].match.get("winner_team"),
                                 "map_name": fights[f].match.get("map_name"),
                                 "duration_s": fights[f].match.get("duration_s")} for f, (s, _) in sorted(status.items())])
    fstatus_all = fstatus_all.merge(groups, on="fight_id", how="left")
    fstatus_all["fold"] = fstatus_all["fight_id"].map(fold_of(manifest))
    fstatus_all["used"] = fstatus_all["fight_id"].isin(labelled)
    fstatus_all["n_snapshots"] = fstatus_all["fight_id"].map(meta.groupby("fight_id").size()).fillna(0).astype(int)
    fstatus_all.to_csv(out / "fights.csv", index=False)
    y = attach_labels(meta, labels)
    w = match_weights(meta) if cfg.get("match_equal_weights", True) else np.ones(len(meta))
    folds = meta["fight_id"].map(fold_of(manifest)).to_numpy()
    if np.isnan(folds.astype(float)).any():
        raise ValueError("snapshot without fold")
    folds = folds.astype(int)

    report = {"experiment": cfg["experiment"], "config_path": cfg_path, "config": cfg, "versions": versions(),
              "warning": "Exploratory offline prediction metrics. Not evidence of policy strength or real win rate.",
              "inputs": {"tables_dir": cfg["tables_dir"], "table_sha256": input_hashes(cfg["tables_dir"]),
                         "replays_found": int(len(recs))},
              "data": {"fights_loaded": len(fights),
                       "label_status": pd.Series([s for s, _ in status.values()]).value_counts().to_dict(),
                       "fights_used": len(labelled), "duplicates_dropped": dup_dropped, "groups": int(groups[groups.fight_id.isin(labelled)].group_id.nunique()),
                       "snapshots": int(len(X)), "views_per_fight": 2,
                       "snapshot_policy": f"t = {sc['t_min_s']}, +{sc['dt_s']} ... while t < duration_s; both team views",
                       "snapshots_per_fight": meta.groupby("fight_id").size().describe().round(1).to_dict(),
                       "feature_matrix_sha256": _hash_df(X), "labels_sha256": _hash_df(labels)},
              "split": {"k": manifest["k"], "seed": manifest["seed"], "sha256": manifest["sha256"]},
              "experiments": {}}

    kinds = list(cfg["models"].keys())
    for exp_name, exp in cfg["feature_sets"].items():
        names = feature_set(exp["groups"], exp.get("mode", "restricted"))
        pred, fold_info = cross_validate(X, y, w, meta, folds, names, cfg["models"], cfg.get("min_count", 2))
        ev, per = evaluate(pred, kinds, cfg.get("bootstrap", {}))
        d = out / exp_name
        d.mkdir(exist_ok=True)
        pred.to_csv(d / "oof_predictions_by_snapshot.csv", index=False)
        per.to_csv(d / "oof_metrics_by_fight.csv", index=False)
        entry = {"mode": exp.get("mode", "restricted"), "groups": exp["groups"], "features": names,
                 "role": exp.get("role", "ablation"), "folds": fold_info, **ev}
        # final models on all labelled data (for inspection / later use), with save-load check
        if exp.get("save_final", False):
            numeric = [n for n in names if n not in fields.CATEGORICAL]
            cat = [n for n in names if n in fields.CATEGORICAL]
            checks = {}
            for kind, params in cfg["models"].items():
                pipe = Pipeline(Preprocessor(numeric, cat, cfg.get("min_count", 2)), make_model(kind, params))
                pipe.fit(X[names], y, w)
                p1 = pipe.predict_proba(X[names])
                path = d / "final_models" / f"{kind}.json"
                pipe.save(path)
                p2 = Pipeline.load(path).predict_proba(X[names])
                checks[kind] = {"path": str(path), "max_abs_diff_after_reload": float(np.max(np.abs(p1 - p2)))}
            entry["final_models"] = checks
        report["experiments"][exp_name] = entry
        print(f"[{exp_name}] " + "  ".join(
            f"{k}: LL={ev['overall'][k]['log_loss']:.4f} Brier={ev['overall'][k]['brier']:.4f}" for k in kinds), flush=True)

    report["runtime_s"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(fields.feature_rows()).to_csv(out / "feature_whitelist.csv", index=False)
    print(f"written to {out.resolve()}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tables", default=None, help="override tables_dir")
    ap.add_argument("--out", default=None, help="override out_dir")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.tables:
        cfg["tables_dir"] = a.tables
    if a.out:
        cfg["out_dir"] = a.out
    run(cfg, a.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
