import random

import numpy as np
import pytest

from maraabsp.acquisition import controller as ctl
from maraabsp.acquisition.env import Cost, Env, public_view
from maraabsp.acquisition.rollouts import collect
from maraabsp.acquisition.utility import Utility, dataset, vector
from maraabsp.benchmark.build import generate_crossed
from maraabsp.benchmark.templates import SPLITS
from maraabsp.decision.loss import loss_matrix
from maraabsp.extraction.extractor import Extraction, categorize, predict_edges

L = loss_matrix(c_UA=10, c_IR=2, c_UD=2, c_UE=1)
CFG = {"k": 8, "J": 2, "eta": 1.0, "budget_factor": 2}


class FakeModel:
    """Deterministic stand-in: token count = words + 50; probabilities depend only on the prompt text."""
    def n_tokens(self, e, q):
        return len(e.split()) + len(q.split()) + 50

    def score(self, e, q):
        g = np.random.default_rng(len(e) * 7919 + len(q))
        return {"logp": np.log(g.dirichlet([1, 1, 1])).tolist(), "tokens": self.n_tokens(e, q), "latency": 0.1}


def make_env(x, r=0.4, use_edges=True, cfg=CFG):
    texts = [s["text"] for s in x["spans"]]
    kappa, rng = [categorize(t) for t in texts], random.Random(x["id"])
    rho = [rng.random() for _ in texts]
    M = [i for i, k in enumerate(kappa) if k not in ("neutral", "rule") and rho[i] > 0.7]
    v = np.random.default_rng(len(x["context"])).normal(size=(len(texts), 8))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sim = v @ v.T
    ext = Extraction(kappa, rho, predict_edges(texts, kappa), M, 300, 0.01, 40, sim)
    return Env(x, r, ext, [rng.random() / 10 for _ in texts], 200, FakeModel(), cfg, use_edges)


@pytest.fixture(scope="module")
def data():
    return generate_crossed(SPLITS["train"][:2], ("dev",), 1, 3, {"short": 4, "medium": 14}, "u", "train")


def test_env_has_no_access_to_labels_or_gold_annotations(data):
    for x in data[:5]:
        v = public_view(x)
        assert set(v) == {"id", "query", "spans"} and all(set(s) == {"text"} for s in v["spans"])
        assert make_env(x).x == v


def test_candidates_are_feasible_new_and_capped(data):
    for x in data[:15]:
        env = make_env(x)
        E = frozenset(env.sel.ids)
        c = env.candidates(E, set(), env.budget)
        assert len(c) <= env.k and all(a.cost <= env.budget and a.add and not a.add & E for a in c)
        assert all(a.cost == env.prompt_tokens(E | a.add) for a in c)
        assert not {a.key for a in env.candidates(E, {c[0].key}, env.budget)} & {c[0].key}
        assert env.candidates(E, set(), 0) == []


def test_run_respects_the_budget_and_step_limit_and_only_adds_evidence(data):
    always = ctl.fixed_steps(99, ctl.by_relevance)
    for x in data[:15]:
        for cfg in (CFG, {**CFG, "J": 1}, {**CFG, "budget_factor": 0.8}):
            env = make_env(x, cfg=cfg)
            res = ctl.run(env, always, 1.0, L)
            assert res.steps == len(res.actions) <= cfg["J"]
            assert sum(a["cost"] for a in res.actions) <= env.budget
            assert set(env.sel.ids) <= res.E and res.cost.calls == res.steps + 1
            assert res.cost.decision_tokens == env.prompt_tokens(env.sel.ids) + sum(a["cost"] for a in res.actions)


def test_learned_chooser_stops_unless_utility_exceeds_epsilon(data):
    class Const:
        use_edges = True

        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)
    env = make_env(data[0])
    assert ctl.run(env, ctl.learned(Const(0.0), L, 0.0, 0.0), 1.0, L).steps == 0      # not strictly above epsilon
    assert ctl.run(env, ctl.learned(Const(5.0), L, 5e-4, 0.0), 1.0, L).steps == CFG["J"]
    assert ctl.run(env, ctl.learned(Const(0.1), L, 1.0, 0.0), 1.0, L).steps == 0      # the cost outweighs the gain


def test_verification_is_diagnostic_only(data):
    for x in data[:10]:
        a, b = make_env(x), make_env(x)
        b.verify = lambda E: False
        for choose in (ctl.never, ctl.fixed_steps(2, ctl.by_relevance)):
            ra, rb = ctl.run(a, choose, 1.0, L), ctl.run(b, choose, 1.0, L)
            assert (ra.d, ra.E, ra.actions) == (rb.d, rb.E, rb.actions)      # the check changes nothing
            assert ra.verified and not rb.verified                          # but its result is recorded


def test_no_escalation_never_returns_h(data):
    assert all(ctl.run(make_env(x), ctl.never, 1.0, L, escalate=False).d in "AD" for x in data[:10])


def test_verification_and_hard_links_are_vacuous_under_closure_selection(data):
    for x in data:
        env = make_env(x)
        E = frozenset(env.sel.ids)
        assert env.verify(E)
        for a in env.candidates(E, set(), env.budget):
            assert env.verify(E | a.add)


def test_soft_link_is_the_highest_similarity_to_a_retained_span(data):
    env = make_env(data[0])
    E = frozenset(env.sel.ids)
    cands = env.candidates(E, set(), env.budget)
    for a in cands:
        f = env.features(E, a)
        want = 0.0 if a.kind == "full" else max(env.ext.sim[a.seed][j] for j in E)
        assert f["soft_link"] == pytest.approx(want) and not {"last_v", "unresolved"} & set(f)
    assert {a.kind for a in cands} == {"retrieve", "full"}
    assert env.soft_link(0, frozenset()) == 0.0
    i = next(a for a in cands if a.kind == "retrieve")
    p, f = dict(A=.2, D=.3, I=.5), env.features(E, i)
    for use_edges in (True, False):     # kept in the no-edges ablation, because it uses no predicted edges
        assert not np.array_equal(vector(p, L, f, use_edges), vector(p, L, {**f, "soft_link": 9.0}, use_edges))


def test_step_matched_ablations_never_take_more_steps_or_use_full_context(data):
    for x in data[:10]:
        for n in (0, 1, 2):
            for pick in (ctl.by_relevance, ctl.at_random(random.Random(1))):
                r = ctl.run(make_env(x), ctl.fixed_steps(n, pick), 1.0, L)
                assert r.steps <= n and all(a["kind"] == "retrieve" for a in r.actions)


def test_cost_views():
    c = Cost(proxy_tokens=300, encoder_tokens=360, query_encoder_tokens=60, decision_tokens=250)
    assert c.view_a() == 910 and c.view_b() == 610 and c.view_b(10) == 640 and c.view_c() == 310
    assert c.view_b(1) == c.view_a()


def test_rollout_targets_and_utility_models(data, tmp_path):
    rows = [r for k, x in enumerate(data[:20]) for r in collect(make_env(x), x["label"], x["id"], k)]
    assert {r["t"] for r in rows} == {0, 1}
    X, t = dataset(rows, 1.0, L)
    assert len(X) == len(rows) and (t < 0).any() and (t > 0).any()      # harmful acquisitions are kept
    assert X.shape[1] - dataset(rows, 1.0, L, use_edges=False)[0].shape[1] == 1
    # the features do not depend on the label
    flipped = [{**r, "y": "A" if r["y"] != "A" else "D"} for r in rows]
    assert np.array_equal(X, dataset(flipped, 1.0, L)[0])
    for kind in ("ridge", "lightgbm"):
        m = Utility.fit(kind, X, t)
        m.save(tmp_path / kind)
        assert np.allclose(m.predict(X[:9]), Utility.load(tmp_path / kind).predict(X[:9]))
    f = rows[0]["f"]
    assert len(vector(dict(A=.2, D=.3, I=.5), L, f)) == X.shape[1]


def test_removing_an_always_zero_feature_does_not_change_predictions():
    """Amendment 2: the unresolved-dependency count is always 0 when edges are used."""
    g = np.random.default_rng(4)
    X, Xn = g.normal(size=(1200, 6)), g.normal(size=(300, 6))
    t = X[:, 0] * X[:, 1] + g.normal(scale=.2, size=1200)
    zero = lambda A: np.hstack([A, np.zeros((len(A), 1))])
    for kind in ("ridge", "lightgbm"):
        a = Utility.fit(kind, X, t).predict(Xn)
        b = Utility.fit(kind, zero(X), t).predict(zero(Xn))
        assert np.allclose(a, b, atol=1e-10) and np.std(a) > 0.01


def test_tree_walker_matches_lightgbm():
    import lightgbm as lgb
    g = np.random.default_rng(0)
    X = np.round(g.normal(size=(1500, 6)), 2)          # rounding creates ties with split thresholds
    X[:, 5] = g.integers(0, 2, 1500)
    t = X[:, 0] * (X[:, 5] > 0) + np.abs(X[:, 1]) + g.normal(scale=.1, size=1500)
    m = Utility.fit("lightgbm", X, t)
    b = lgb.train({"objective": "l2", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 30, "seed": 20261201,
                   "deterministic": True, "force_row_wise": True, "num_threads": 1, "verbosity": -1},
                  lgb.Dataset(X, t), num_boost_round=200)
    Xn = np.round(g.normal(size=(800, 6)), 2)
    Xn[:100] = 0
    assert np.allclose(m.predict(Xn), b.predict(Xn, num_threads=1), atol=1e-9) and np.std(m.predict(Xn)) > 0.1
    const = Utility.fit("lightgbm", X, np.full(1500, 0.3))       # constant targets: no splits at all
    assert np.allclose(const.predict(Xn[:5]), 0.3)


def test_matched_coverage_uses_exactly_c_and_ignores_verification():
    from maraabsp.experiments.phase5_report import matched_losses
    sure_d, sure_a = np.log([.01, .98, .01]).tolist(), np.log([.99, .005, .005]).tolist()
    unsure = np.log([.3, .3, .4]).tolist()
    rows = [dict(y="D", logp=sure_d, verified=True), dict(y="A", logp=unsure, verified=True),
            dict(y="A", logp=sure_a, verified=False), dict(y="I", logp=unsure, verified=True)]
    got = matched_losses(rows, 0.5, 1.0, L)
    assert got.tolist() == [0, 1, 0, 0]       # the two most certain are taken; the rest are escalated
    assert got.tolist() == matched_losses([{**r, "verified": True} for r in rows], 0.5, 1.0, L).tolist()
    assert matched_losses([dict(y="A", logp=None, verified=True)], 0.5, 1.0, L) is None


def test_bootstrap_is_paired_and_break_even_is_right():
    from maraabsp.experiments.phase5_report import Boot, break_even
    b = Boot(["a", "a", "b", "c"], 500, 0)
    same = b.diff([1, 2, 3, 4], [1, 2, 3, 4])
    assert same == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    shifted = b.diff([0, 1, 2, 3], [1, 2, 3, 4])
    assert np.allclose([shifted["ci_low"], shifted["ci_high"]], -1)
    m = {"proxy": 300, "encoder": 0, "decision": 250}
    assert break_even(m, 500) == 2 and 250 + 300 / 2 < 500 <= 250 + 300 / 1
    assert break_even({"proxy": 300, "encoder": 380, "decision": 250}, 500) is None
    k = break_even({"proxy": 250, "encoder": 0, "decision": 250}, 500)      # K = 1 only ties, so K = 2 is needed
    assert k == 2


def test_the_test_split_is_refused_without_committed_frozen_7b_models(tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "maraabsp.experiments.phase5", "eval", "--tag", "pytest_guard",
                        "--split", "test", "--limit", "2"], capture_output=True, text=True)
    import pathlib
    d = pathlib.Path("results/phase5/pytest_guard")
    if d.exists():
        d.rmdir()
    assert r.returncode != 0 and "TEST RUN REFUSED" in r.stderr
    assert "--model main" in r.stderr and "--limit" in r.stderr and "not committed" in r.stderr
