"""Tests for ba_wp (synthetic data only). Run from the repo root:

    python -m unittest discover -s tests -p "test_wp_*.py" -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ba_wp import fields  # noqa: E402
from ba_wp.data import TrueState, split_by_fight  # noqa: E402
from ba_wp.dataset import build, match_weights, snapshot_times  # noqa: E402
from ba_wp.metrics import match_equal, weighted_auc  # noqa: E402
from ba_wp.models import GBTModel, LogisticModel, Pipeline, Preprocessor, make_model, UNK  # noqa: E402
from ba_wp.observation import belief_features, observe  # noqa: E402
from ba_wp.split import duplicate_groups, fold_of, make_manifest  # noqa: E402
from ba_wp.synth import make_fights, write_tables  # noqa: E402
from ba_wp.train import run  # noqa: E402

FEATS = [f for f in fields.features_for(["time", "context", "own_force", "own_activity", "kills_assumed", "own_rating"],
                                         fields.ALLOWED_EXPERIMENTAL)]


def _fights(n=6, seed=0, **kw):
    return split_by_fight(make_fights(n, seed, units_per_team=12, **kw))


def _replace(ts: TrueState, **kw) -> TrueState:
    d = dict(ts.__dict__)
    d.update(kw)
    return TrueState(**d)


def _team_ids(ts, team):
    return set(ts.units.loc[ts.units.team == team, "net_id"])


def tiny_state():
    """Hand-made fight: Alpha units 1 (spawn 0), 2 (spawn 50, dies 100), 3 (spawn 200, refunded 250);
    Bravo unit 9."""
    units = pd.DataFrame([
        {"fight_id": 1, "net_id": 1, "player": "a", "team": "Alpha", "source": "own", "unit_type_id": 5, "cost": 100, "spawn_s": 0, "death_s": np.nan},
        {"fight_id": 1, "net_id": 2, "player": "a", "team": "Alpha", "source": "own", "unit_type_id": 5, "cost": 50, "spawn_s": 50, "death_s": 100},
        {"fight_id": 1, "net_id": 2, "player": "b", "team": "Alpha", "source": "transferred", "unit_type_id": 5, "cost": 50, "spawn_s": 50, "death_s": 100},
        {"fight_id": 1, "net_id": 3, "player": "a", "team": "Alpha", "source": "own", "unit_type_id": 7, "cost": 10, "spawn_s": 200, "death_s": np.nan},
        {"fight_id": 1, "net_id": 9, "player": "z", "team": "Bravo", "source": "own", "unit_type_id": 8, "cost": 300, "spawn_s": 0, "death_s": np.nan},
    ])
    deaths = pd.DataFrame([{"fight_id": 1, "t_s": 100, "killer_net_id": 9, "victim_net_id": 2},
                           {"fight_id": 1, "t_s": 100, "killer_net_id": 9, "victim_net_id": 2}])  # duplicate event
    removals = pd.DataFrame([{"fight_id": 1, "t_s": 100.4, "net_id": 2}, {"fight_id": 1, "t_s": 250, "net_id": 3}])
    hp = pd.DataFrame([{"fight_id": 1, "t_s": 1.0, "net_id": 1, "hp": 10.0},
                       {"fight_id": 1, "t_s": 90.0, "net_id": 1, "hp": 6.0},
                       {"fight_id": 1, "t_s": 51.0, "net_id": 2, "hp": 20.0},
                       {"fight_id": 1, "t_s": 95.0, "net_id": 2, "hp": 5.0},
                       {"fight_id": 1, "t_s": 1.0, "net_id": 9, "hp": 35.0}])
    shots = pd.DataFrame([{"fight_id": 1, "t_s": 80.0, "shooter_net_id": 1}, {"fight_id": 1, "t_s": 85.0, "shooter_net_id": 9}])
    parts = pd.DataFrame([{"fight_id": 1, "player": "a", "team": "Alpha", "old_rating": 2000.0, "deserter": False},
                          {"fight_id": 1, "player": "z", "team": "Bravo", "old_rating": 2400.0, "deserter": False}])
    match = {"fight_id": 1, "map_name": "Coast", "duration_s": 600, "winner_team": "Bravo"}
    return TrueState(1, match, parts, units, deaths, removals, hp, shots)


class TestLifecycleAndTime(unittest.TestCase):
    def test_spawn_death_refund_boundaries(self):
        f = belief_features(observe(tiny_state(), "Alpha"), [0, 49, 50, 99.9, 100, 199, 200, 250, 300]).set_index("elapsed_s")
        self.assertEqual(f.loc[0, "own_n_alive"], 1)
        self.assertEqual(f.loc[49, "own_n_alive"], 1)
        self.assertEqual(f.loc[50, "own_n_alive"], 2)            # spawn at t is visible at t
        self.assertEqual(f.loc[99.9, "own_n_alive"], 2)
        self.assertEqual(f.loc[100, "own_n_alive"], 1)           # death at t
        self.assertEqual(f.loc[100, "own_n_lost"], 1)            # duplicate death counted once
        self.assertEqual(f.loc[100, "own_cost_lost"], 50)
        self.assertEqual(f.loc[200, "own_n_alive"], 2)
        self.assertEqual(f.loc[250, "own_n_alive"], 1)           # refund removal ends life ...
        self.assertEqual(f.loc[250, "own_n_lost"], 1)            # ... but is not a loss
        self.assertEqual(f.loc[250, "own_n_deployed"], 3)        # transferred duplicate row ignored

    def test_hp_forward_fill_stays_in_unit_lifetime(self):
        f = belief_features(observe(tiny_state(), "Alpha"), [0.5, 60, 96, 101]).set_index("elapsed_s")
        self.assertTrue(np.isnan(f.loc[0.5, "own_hp_frac"]))    # no hp record yet -> missing, no back-fill
        self.assertAlmostEqual(f.loc[60, "own_hp_frac"], (10 + 20) / (10 + 20))
        self.assertAlmostEqual(f.loc[96, "own_hp_frac"], (6 + 5) / (10 + 20))
        self.assertAlmostEqual(f.loc[101, "own_hp_frac"], 6 / 10)   # dead unit's hp not carried over
        self.assertEqual(f.loc[96, "own_hits_taken_60s"], 2)

    def test_row_order_and_info_age(self):
        ts = tiny_state()
        shuffled = _replace(ts, hp=ts.hp.sample(frac=1, random_state=1), deaths=ts.deaths.iloc[::-1],
                            removals=ts.removals.iloc[::-1], units=ts.units.sample(frac=1, random_state=2))
        T = np.arange(0, 400, 7.0)
        a = belief_features(observe(ts, "Alpha"), T)
        b = belief_features(observe(shuffled, "Alpha"), T)
        pd.testing.assert_frame_equal(a, b)
        f = a.set_index("elapsed_s")
        self.assertTrue(np.isnan(f.loc[77, "since_own_shot_s"]))
        self.assertAlmostEqual(f.loc[84, "since_own_shot_s"], 4.0)

    def test_snapshot_times_stop_before_end(self):
        np.testing.assert_allclose(snapshot_times(250, 60, 60), [60, 120, 180, 240])
        np.testing.assert_allclose(snapshot_times(240, 60, 60), [60, 120, 180])
        self.assertEqual(len(snapshot_times(50, 60, 60)), 0)


class TestCausalityAndPermissions(unittest.TestCase):
    def test_future_rows_do_not_change_past_features(self):
        for fid, ts in _fights(4, seed=3).items():
            t_cut = 300.0
            T = np.array([60.0, 120.0, 240.0, 300.0])
            base = belief_features(observe(ts, "Alpha"), T)
            fut = lambda df, col="t_s": df[col] > t_cut  # noqa: E731
            d = ts.deaths.copy()
            d.loc[fut(d), "t_s"] = d.loc[fut(d), "t_s"] + 5
            extra = d[d.t_s > t_cut].head(3).copy()
            hp = ts.hp.copy()
            hp.loc[fut(hp), "hp"] = 0.0
            u = ts.units.copy()
            u.loc[u.spawn_s > t_cut, "cost"] = 99999
            new_unit = u.iloc[[0]].assign(net_id=10 ** 7, spawn_s=t_cut + 1)
            changed = _replace(ts, deaths=pd.concat([d, extra]), hp=hp, units=pd.concat([u, new_unit]),
                               shots=pd.concat([ts.shots, ts.shots.assign(t_s=t_cut + 10)]),
                               removals=ts.removals.assign(t_s=np.where(ts.removals.t_s > t_cut, t_cut + 1, ts.removals.t_s)),
                               match={**ts.match, "duration_s": 99999, "winner_team": "Draw"})
            pd.testing.assert_frame_equal(base, belief_features(observe(changed, "Alpha"), T))

    def test_hidden_enemy_does_not_change_observation(self):
        for fid, ts in _fights(3, seed=5).items():
            T = np.arange(60, 600, 60.0)
            base = belief_features(observe(ts, "Alpha"), T)
            enemy = _team_ids(ts, "Bravo")
            hp = ts.hp.copy()
            hp.loc[hp.net_id.isin(enemy), "hp"] = 1.0
            shots = pd.concat([ts.shots, pd.DataFrame({"fight_id": fid, "t_s": [70.0, 80.0],
                                                       "shooter_net_id": list(enemy)[:2]})])
            # enemy unit hp / shots / costs / spawns / removals / ratings are hidden information
            u = ts.units.copy()
            u.loc[u.team == "Bravo", "cost"] = 1
            u.loc[u.team == "Bravo", "spawn_s"] = 0
            parts = ts.participants.copy()
            parts.loc[parts.team == "Bravo", "old_rating"] = 0
            changed = _replace(ts, hp=hp, shots=shots, units=u, participants=parts,
                               removals=ts.removals[~ts.removals.net_id.isin(enemy)])
            pd.testing.assert_frame_equal(base, belief_features(observe(changed, "Alpha"), T))
            # restricted columns only: the observation holds no enemy unit rows
            o = observe(ts, "Alpha")
            self.assertFalse(set(o.units.net_id) & enemy)
            self.assertFalse(set(o.hp.net_id) & enemy)
            self.assertFalse(set(o.losses.net_id) & enemy)

    def test_restricted_feature_set_excludes_enemy_kills(self):
        f = belief_features(observe(tiny_state(), "Bravo"), [150]).iloc[0]
        self.assertEqual(f["kills_by_own"], 1)                    # exists only as experimental group
        main = fields.features_for(["time", "context", "own_force", "own_activity"], fields.ALLOWED_RESTRICTED)
        self.assertNotIn("kills_by_own", main)
        with self.assertRaises(PermissionError):
            fields.features_for(["kills_assumed"], fields.ALLOWED_RESTRICTED)

    def test_labels_and_forbidden_fields_never_features(self):
        for n in ["winner_team", "duration_s", "fight_id", "player", "y", "new_rating", "elo_high"]:
            with self.assertRaises(PermissionError):
                fields.check_feature_names(["elapsed_s", n])
        with self.assertRaises(PermissionError):
            fields.check_feature_names(["elapsed_s", "some_new_column"])
        X, meta, labels, _ = build(_fights(4, seed=1), 60, 60)
        self.assertTrue(set(fields.FORBIDDEN_NAMES).isdisjoint(X.columns))
        self.assertTrue(set(X.columns) <= set(fields.FEATURE_BY_NAME))
        # flipping the label does not change any feature
        fs = _fights(4, seed=1)
        flipped = {f: _replace(ts, match={**ts.match, "winner_team": "Alpha" if ts.match["winner_team"] == "Bravo" else "Bravo"})
                   for f, ts in fs.items()}
        X2, meta2, labels2, _ = build(flipped, 60, 60)
        pd.testing.assert_frame_equal(X, X2)
        self.assertFalse((labels.y.values == labels2.y.values).any())


class TestSplit(unittest.TestCase):
    def _manifest(self, seed=11):
        recs = pd.DataFrame({"fight_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                             "replay_sha256": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "a"],
                             "fingerprint": ["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x5", "x11"]})
        g = duplicate_groups(recs)
        strat = {f: ("Alpha" if f % 2 else "Bravo") for f in recs.fight_id}
        return g, make_manifest(g, strat, k_max=4, seed=seed)

    def test_duplicates_grouped_and_same_fold(self):
        g, m = self._manifest()
        gid = dict(zip(g.fight_id, g.group_id))
        self.assertEqual(gid[11], gid[1])        # same file hash
        self.assertEqual(gid[10], gid[5])        # same content fingerprint, different id
        fo = fold_of(m)
        self.assertEqual(fo[11], fo[1])
        self.assertEqual(fo[10], fo[5])

    def test_all_views_and_snapshots_same_fold(self):
        fs = _fights(8, seed=2)
        g = duplicate_groups(pd.DataFrame({"fight_id": list(fs)}))
        m = make_manifest(g, {f: ts.match["winner_team"] for f, ts in fs.items()}, 3, 0)
        X, meta, labels, _ = build(fs, 60, 60)
        meta["fold"] = meta.fight_id.map(fold_of(m))
        self.assertTrue((meta.groupby("fight_id")["fold"].nunique() == 1).all())
        self.assertTrue((meta.groupby("fight_id")["view_team"].nunique() == 2).all())

    def test_reproducible(self):
        _, a = self._manifest(seed=11)
        _, b = self._manifest(seed=11)
        _, c = self._manifest(seed=12)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual(a["assignments"], b["assignments"])
        self.assertNotEqual(a["sha256"], c["sha256"])

    def test_k_limited_by_minority_class(self):
        g = duplicate_groups(pd.DataFrame({"fight_id": [1, 2, 3, 4, 5]}))
        m = make_manifest(g, {1: "A", 2: "A", 3: "A", 4: "B", 5: "B"}, k_max=5, seed=0)
        self.assertEqual(m["k"], 2)
        with self.assertRaises(ValueError):
            make_manifest(g, {1: "A", 2: "A", 3: "A", 4: "A", 5: "B"}, k_max=5, seed=0)


class TestPreprocessAndModels(unittest.TestCase):
    def test_fit_on_train_only_unknown_and_missing(self):
        tr = pd.DataFrame({"a": [1.0, np.nan, 3.0, 5.0], "map": ["X", "X", "Y", "Y"]})
        te = pd.DataFrame({"a": [np.nan, 1000.0], "map": ["Z", "X"]})
        p = Preprocessor(["a"], ["map"], min_count=2).fit(tr)
        snap = json.dumps(p.to_dict(), sort_keys=True)
        Xt = p.transform(te)
        self.assertEqual(json.dumps(p.to_dict(), sort_keys=True), snap)     # transform does not refit
        self.assertEqual(p.median["a"], 3.0)
        self.assertIn("a__missing", p.names)
        self.assertFalse(np.isnan(Xt).any())
        names = p.names
        self.assertEqual(Xt[0, names.index(f"map={UNK}")], 1.0)
        self.assertEqual(Xt[1, names.index("map=X")], 1.0)
        # test rows can never move fitted statistics
        p2 = Preprocessor(["a"], ["map"], min_count=2).fit(tr)
        self.assertEqual(p2.to_dict(), p.to_dict())

    def test_cv_preprocessing_ignores_held_out_values(self):
        fs = _fights(6, seed=4)
        X, meta, labels, _ = build(fs, 60, 60)
        y = meta.merge(labels, on=["fight_id", "view_team"])["y"].to_numpy()
        test = meta.fight_id == meta.fight_id.iloc[0]
        names = ["elapsed_s", "own_n_alive", "own_hp_frac", "map"]
        a = Pipeline(Preprocessor(names[:-1], ["map"]), LogisticModel(1.0)).fit(X.loc[~test, names], y[~test])
        X2 = X.copy()
        X2.loc[test, "own_n_alive"] = 1e6
        X2.loc[test, "map"] = "NeverSeen"
        b = Pipeline(Preprocessor(names[:-1], ["map"]), LogisticModel(1.0)).fit(X2.loc[~test, names], y[~test])
        np.testing.assert_allclose(a.model.coef, b.model.coef)
        self.assertTrue(np.isfinite(b.predict_proba(X2.loc[test, names])).all())

    def test_models_learn_simple_signal(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 3))
        y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0).astype(float)
        for m in (LogisticModel(1.0), GBTModel(n_estimators=60, learning_rate=0.2, min_leaf_weight=5)):
            p = m.fit(X, y).predict_proba(X)
            self.assertGreater(((p > 0.5) == y).mean(), 0.85, m.kind)

    def test_match_equal_metrics(self):
        # fight 1: 10 snapshots perfectly predicted, fight 2: 1 snapshot badly predicted
        df = pd.DataFrame({"fight_id": [1] * 10 + [2], "y": [1] * 10 + [1], "p": [0.99] * 10 + [0.01]})
        m = match_equal(df, "p")
        self.assertAlmostEqual(m["brier"], (0.01 ** 2 + 0.99 ** 2) / 2)
        self.assertIsNone(m["auroc"])                                       # one class only
        self.assertAlmostEqual(weighted_auc([0, 1, 0, 1], [0.1, 0.9, 0.5, 0.5], [1, 1, 1, 1]), 0.875)
        w = match_weights(pd.DataFrame({"fight_id": [1] * 10 + [2], "t_s": range(11)}))
        self.assertAlmostEqual(w[:10].sum(), w[10:].sum())


class TestEndToEnd(unittest.TestCase):
    def test_cpu_train_eval_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tab = write_tables(make_fights(14, 0, units_per_team=10, draw_every=7, dup_of=2), Path(tmp) / "tables")
            cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/wp/synthetic.json").read_text())
            cfg.update(tables_dir=str(tab), out_dir=str(Path(tmp) / "out"), replay_dirs=[])
            cfg["bootstrap"]["n"] = 50
            cfg["models"]["gbt"]["n_estimators"] = 20
            r1 = run(cfg)
            r2 = run(cfg)
            self.assertEqual(r1["split"]["sha256"], r2["split"]["sha256"])
            self.assertEqual(r1["data"]["feature_matrix_sha256"], r2["data"]["feature_matrix_sha256"])
            self.assertEqual(r1["data"]["label_status"].get("draw"), 2)
            self.assertEqual(r1["data"]["duplicates_dropped"], [9002])
            main = r1["experiments"]["main"]
            for kind, chk in main["final_models"].items():
                self.assertEqual(chk["max_abs_diff_after_reload"], 0.0, kind)
            for k in ("constant", "logistic", "gbt"):
                self.assertEqual(r1["experiments"]["main"]["overall"][k], r2["experiments"]["main"]["overall"][k])
            exp_dir = Path(cfg["out_dir"]) / cfg["experiment"]
            pred = pd.read_csv(exp_dir / "main" / "oof_predictions_by_snapshot.csv")
            self.assertTrue((pred.groupby("fight_id")["fold"].nunique() == 1).all())
            self.assertNotIn(9002, set(pred.fight_id))
            pipe = Pipeline.load(exp_dir / "main" / "final_models" / "gbt.json")
            p_new = pipe.predict_proba(_features_for(pipe))         # unseen map -> UNK, still finite
            self.assertEqual(len(p_new), 1)
            self.assertTrue(np.isfinite(p_new).all())


def _features_for(pipe):
    fs = split_by_fight(make_fights(1, 99, units_per_team=5))
    ts = next(iter(fs.values()))
    ts = _replace(ts, match={**ts.match, "map_name": "UnseenMap"})
    X = belief_features(observe(ts, "Alpha"), [120.0])
    return X[pipe.pre.numeric + pipe.pre.categorical]


if __name__ == "__main__":
    unittest.main()
