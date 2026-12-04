"""Preprocessing and three small models in numpy only (the repo depends on numpy + pandas; no
scikit-learn). Every fitted parameter comes from the rows passed to fit() (= the training fold).

  Preprocessor  median imputation + missing indicators + standardisation (numeric),
                vocabulary with UNK (categorical); all fitted on train.
  ConstantModel weighted training-fold win rate.
  LogisticModel L2 logistic regression, Newton/IRLS, sample weights.
  GBTModel      gradient boosted depth-limited trees on train-fold quantile bins (logloss).
All objects serialise to plain JSON (to_dict / from_dict).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

UNK = "__UNK__"
EPS = 1e-12


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class Preprocessor:
    def __init__(self, numeric: list[str], categorical: list[str], min_count: int = 2):
        self.numeric, self.categorical, self.min_count = list(numeric), list(categorical), min_count
        self.median, self.mean, self.std, self.indicators, self.vocab = {}, {}, {}, [], {}

    def fit(self, X: pd.DataFrame):
        for c in self.numeric:
            v = pd.to_numeric(X[c], errors="coerce").astype(float)
            med = float(v.median()) if v.notna().any() else 0.0
            self.median[c] = med
            if v.isna().any():
                self.indicators.append(c)
            f = v.fillna(med)
            self.mean[c] = float(f.mean())
            sd = float(f.std(ddof=0))
            self.std[c] = sd if sd > 1e-9 else 1.0
        for c in self.categorical:
            vc = X[c].astype(str).value_counts()
            self.vocab[c] = sorted(vc[vc >= self.min_count].index.tolist())
        return self

    @property
    def names(self) -> list[str]:
        out = list(self.numeric) + [f"{c}__missing" for c in self.indicators]
        for c in self.categorical:
            out += [f"{c}={v}" for v in self.vocab[c]] + [f"{c}={UNK}"]
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.numeric:
            v = pd.to_numeric(X[c], errors="coerce").astype(float).to_numpy()
            v = np.where(np.isnan(v), self.median[c], v)
            cols.append((v - self.mean[c]) / self.std[c])
        for c in self.indicators:
            cols.append(pd.to_numeric(X[c], errors="coerce").isna().to_numpy(float))
        for c in self.categorical:
            s = X[c].astype(str).to_numpy()
            voc = self.vocab[c]
            known = np.isin(s, voc)
            for v in voc:
                cols.append((s == v).astype(float))
            cols.append((~known).astype(float))
        return np.column_stack(cols) if cols else np.zeros((len(X), 0))

    def to_dict(self):
        return {"numeric": self.numeric, "categorical": self.categorical, "min_count": self.min_count,
                "median": self.median, "mean": self.mean, "std": self.std,
                "indicators": self.indicators, "vocab": self.vocab}

    @classmethod
    def from_dict(cls, d):
        p = cls(d["numeric"], d["categorical"], d["min_count"])
        p.median, p.mean, p.std = d["median"], d["mean"], d["std"]
        p.indicators, p.vocab = d["indicators"], d["vocab"]
        return p


class ConstantModel:
    kind = "constant"

    def __init__(self):
        self.p = 0.5

    def fit(self, X, y, w=None):
        w = np.ones(len(y)) if w is None else w
        self.p = float(np.clip(np.sum(w * y) / np.sum(w), 1e-6, 1 - 1e-6))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.p)

    def to_dict(self):
        return {"kind": self.kind, "p": self.p}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.p = d["p"]
        return m


class LogisticModel:
    kind = "logistic"

    def __init__(self, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-8):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol
        self.coef = None
        self.intercept = 0.0

    def fit(self, X, y, w=None):
        n, d = X.shape
        w = np.ones(n) if w is None else np.asarray(w, float)
        A = np.column_stack([np.ones(n), X])
        beta = np.zeros(d + 1)
        reg = np.full(d + 1, self.l2)
        reg[0] = 0.0                       # intercept not penalised
        for _ in range(self.max_iter):
            p = _sigmoid(A @ beta)
            g = A.T @ (w * (p - y)) + reg * beta
            H = (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(reg) + 1e-9 * np.eye(d + 1)
            step = np.linalg.solve(H, g)
            beta -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.intercept, self.coef = float(beta[0]), beta[1:]
        return self

    def predict_proba(self, X):
        return _sigmoid(self.intercept + X @ self.coef)

    def to_dict(self):
        return {"kind": self.kind, "l2": self.l2, "intercept": self.intercept, "coef": self.coef.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["l2"])
        m.intercept, m.coef = d["intercept"], np.asarray(d["coef"], float)
        return m


class GBTModel:
    """Newton boosting of small regression trees for log loss. Splits are chosen on quantile bin
    edges computed from the training rows only."""
    kind = "gbt"

    def __init__(self, n_estimators=100, learning_rate=0.05, max_depth=2, min_leaf_weight=5.0,
                 n_bins=16, l2=1.0, subsample=1.0, seed=0):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_leaf_weight, self.n_bins, self.l2 = min_leaf_weight, n_bins, l2
        self.subsample, self.seed = subsample, seed
        self.edges: list[list[float]] = []
        self.trees: list = []
        self.base = 0.0

    def _bin(self, X):
        B = np.zeros(X.shape, dtype=np.int16)
        for j, e in enumerate(self.edges):
            B[:, j] = np.searchsorted(np.asarray(e), X[:, j], side="right")
        return B

    def _grow(self, B, g, h, rows, depth):
        G, H = g[rows].sum(), h[rows].sum()
        leaf = {"v": float(-G / (H + self.l2))}
        if depth >= self.max_depth or H < 2 * self.min_leaf_weight:
            return leaf
        best = (0.0, None, None)
        parent = G * G / (H + self.l2)
        for j, e in enumerate(self.edges):
            nb = len(e) + 1
            if nb < 2:
                continue
            gb = np.bincount(B[rows, j], weights=g[rows], minlength=nb)
            hb = np.bincount(B[rows, j], weights=h[rows], minlength=nb)
            gl, hl = np.cumsum(gb)[:-1], np.cumsum(hb)[:-1]
            gr, hr = G - gl, H - hl
            ok = (hl >= self.min_leaf_weight) & (hr >= self.min_leaf_weight)
            if not ok.any():
                continue
            gain = np.where(ok, gl ** 2 / (hl + self.l2) + gr ** 2 / (hr + self.l2) - parent, -np.inf)
            b = int(np.argmax(gain))
            if gain[b] > best[0] + 1e-12:
                best = (float(gain[b]), j, b)
        if best[1] is None:
            return leaf
        _, j, b = best
        left = rows[B[rows, j] <= b]
        right = rows[B[rows, j] > b]
        return {"f": int(j), "b": int(b), "thr": float(self.edges[j][b]),
                "l": self._grow(B, g, h, left, depth + 1), "r": self._grow(B, g, h, right, depth + 1)}

    @staticmethod
    def _apply(tree, X):
        out = np.empty(len(X))
        stack = [(tree, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if "v" in node:
                out[rows] = node["v"]
                continue
            # bin index <= b  <=>  x < edges[b]  (searchsorted side=right: x >= edge goes right)
            m = X[rows, node["f"]] < node["thr"]
            stack.append((node["l"], rows[m]))
            stack.append((node["r"], rows[~m]))
        return out

    def fit(self, X, y, w=None):
        n, d = X.shape
        w = np.ones(n) if w is None else np.asarray(w, float)
        self.edges = []
        for j in range(d):
            qs = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            # edges are thresholds e: bin = #edges <= x; drop edges equal to the column minimum
            qs = qs[qs > X[:, j].min()] if len(qs) else qs
            self.edges.append(qs.tolist())
        B = self._bin(X)
        p0 = np.clip(np.sum(w * y) / np.sum(w), 1e-6, 1 - 1e-6)
        self.base = float(np.log(p0 / (1 - p0)))
        F = np.full(n, self.base)
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            g, h = w * (p - y), w * p * (1 - p)
            rows = np.arange(n) if self.subsample >= 1 else np.flatnonzero(rng.random(n) < self.subsample)
            t = self._grow(B, g, h, rows, 0)
            self._scale(t, self.learning_rate)
            self.trees.append(t)
            F += self._apply(t, X)
        return self

    def _scale(self, node, s):
        if "v" in node:
            node["v"] *= s
        else:
            self._scale(node["l"], s)
            self._scale(node["r"], s)

    def predict_proba(self, X):
        F = np.full(len(X), self.base)
        for t in self.trees:
            F += self._apply(t, X)
        return _sigmoid(F)

    def to_dict(self):
        hp = {k: getattr(self, k) for k in ("n_estimators", "learning_rate", "max_depth", "min_leaf_weight",
                                             "n_bins", "l2", "subsample", "seed")}
        return {"kind": self.kind, "params": hp, "edges": self.edges, "base": self.base, "trees": self.trees}

    @classmethod
    def from_dict(cls, d):
        m = cls(**d["params"])
        m.edges, m.base, m.trees = d["edges"], d["base"], d["trees"]
        return m


MODELS = {"constant": ConstantModel, "logistic": LogisticModel, "gbt": GBTModel}


def make_model(kind: str, params: dict | None = None):
    return MODELS[kind](**(params or {}))


class Pipeline:
    """Preprocessor + model, fitted together on the training rows only."""

    def __init__(self, pre: Preprocessor, model):
        self.pre, self.model = pre, model

    def fit(self, X: pd.DataFrame, y, w=None):
        self.pre.fit(X)
        self.model.fit(self.pre.transform(X), np.asarray(y, float), w)
        return self

    def predict_proba(self, X: pd.DataFrame):
        return self.model.predict_proba(self.pre.transform(X))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pre": self.pre.to_dict(), "model": self.model.to_dict()}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Preprocessor.from_dict(d["pre"]), MODELS[d["model"]["kind"]].from_dict(d["model"]))
