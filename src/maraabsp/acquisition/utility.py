"""Utility model V_phi(s_t, a): ridge or LightGBM on Section 4.7's features, as changed by Amendments 1 and 2. Targets are realised Delta L
(negative values included). Saved as plain JSON, so the frozen models can be committed and reviewed.

LightGBM is used only for fitting. Predictions walk the saved trees in Python, because loading LightGBM and
running a PyTorch model in one process crashed on macOS. The tests check that both give the same predictions."""
import json
import pathlib

import numpy as np

from ..decision.loss import Y, decide, risks
from ..decision.model import probs

CATEGORIES = ("none", "neutral", "rule", "threshold", "exception", "prerequisite", "authorization",
              "temporal", "negation", "conjunctive")
EDGE_FEATURES = ("linked",)      # Amendment 2 removed "unresolved", which is always 0 when edges are used
SEED = 20261201


def vector(p, L, f, use_edges=True):
    r = min(risks(p, L).values())
    x = [p[y] for y in Y] + [r, f["omega"], f["rho"], f["soft_link"], f["cost"] / 1000, f["is_full"]]
    x += [float(f["category"] == c) for c in CATEGORIES]
    if use_edges:
        x += [f[k] for k in EDGE_FEATURES]
    return np.array(x, dtype=float)


def dataset(rows, T, L, use_edges=True):
    """Labels are used only here, to build the training targets."""
    X, t = [], []
    for r in rows:
        p0, p1 = probs(r["logp_before"], T), probs(r["logp_after"], T)
        X.append(vector(p0, L, r["f"], use_edges))
        t.append(L[r["y"]][decide(p0, L)] - L[r["y"]][decide(p1, L)])
    return np.array(X), np.array(t, dtype=float)


def compact(node):
    """Reduce a LightGBM dump_model() node to what numeric splits need. There are no missing values here."""
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=":
        raise ValueError("only numeric splits are supported")
    return [node["split_feature"], node["threshold"], compact(node["left_child"]), compact(node["right_child"])]


def walk(tree, x):
    while isinstance(tree, list):
        tree = tree[2] if x[tree[0]] <= tree[1] else tree[3]
    return tree


class Utility:
    def __init__(self, kind, params, use_edges=True):
        self.kind, self.params, self.use_edges = kind, params, use_edges

    @classmethod
    def fit(cls, kind, X, t, use_edges=True):
        if kind == "ridge":
            from sklearn.linear_model import Ridge
            mu, sd = X.mean(0), X.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            m = Ridge(alpha=1.0).fit((X - mu) / sd, t)
            return cls(kind, {"mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_.tolist(),
                              "intercept": float(m.intercept_)}, use_edges)
        if kind == "lightgbm":
            import lightgbm as lgb
            b = lgb.train({"objective": "l2", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 30,
                           "seed": SEED, "deterministic": True, "force_row_wise": True, "num_threads": 1,
                           "verbosity": -1}, lgb.Dataset(X, t), num_boost_round=200)
            trees = [compact(t["tree_structure"]) for t in b.dump_model()["tree_info"]]
            return cls(kind, {"trees": trees}, use_edges)
        raise ValueError(kind)

    def predict(self, X):
        X = np.atleast_2d(X)
        if self.kind == "ridge":
            p = self.params
            return (X - np.array(p["mu"])) / np.array(p["sd"]) @ np.array(p["coef"]) + p["intercept"]
        return np.array([sum(walk(t, x) for t in self.params["trees"]) for x in X])

    def save(self, path):
        pathlib.Path(path).write_text(json.dumps({"kind": self.kind, "use_edges": self.use_edges, "params": self.params}))

    @classmethod
    def load(cls, path):
        d = json.loads(pathlib.Path(path).read_text())
        return cls(d["kind"], d["params"], d["use_edges"])
