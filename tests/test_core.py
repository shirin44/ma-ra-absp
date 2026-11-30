import random

import numpy as np
import pytest

from maraabsp.benchmark.build import generate
from maraabsp.benchmark.templates import SPLITS
from maraabsp.compression import evidence as ev
from maraabsp.compression.absp import ABSP, column_scores
from maraabsp.compression.dependency_select import closure, greedy, ilp
from maraabsp.decision.loss import decide, loss_matrix, risks
from maraabsp.metrics.errors import summarize

DEFAULT = dict(c_UA=10, c_IR=2, c_UD=2, c_UE=1)


def test_proposition_1_approval_threshold():
    L, rng, approvals = loss_matrix(**DEFAULT), np.random.default_rng(0), 0
    for q in rng.dirichlet([1, 1, 1], 20000):
        p = dict(zip("ADI", q))
        if decide(p, L) == "A":
            approvals += 1
            assert p["A"] >= 1 - DEFAULT["c_UE"] / DEFAULT["c_UA"] - 1e-9
    assert approvals > 0


def test_decide_minimises_risk():
    L = loss_matrix(**DEFAULT)
    for q in np.random.default_rng(1).dirichlet([1, 1, 1], 500):
        p = dict(zip("ADI", q))
        assert risks(p, L)[decide(p, L)] == min(risks(p, L).values())


def test_column_scores():
    A = np.array([[1, 0, 0], [.5, .5, 0], [.2, .3, .5]])
    assert np.allclose(column_scores(A, "column_sum"), [1.7, .8, .5])
    assert np.allclose(column_scores(A, "normalized"), [1.7 / 3, .8 / 2, .5])


def test_evidence_masks():
    x = generate(4, SPLITS, 1, {"short": 4}, "e")[0]
    full = ev.full_masks(x)
    assert ev.render(x, full) == " ".join(x["context"].split())
    m = ev.random_masks(x, 0.4, 0)
    n = len(x["context"].split())
    assert len(ev.render(x, m).split()) == sum(map(sum, m)) == int(0.4 * n)
    r = ev.restore(m, [1])
    assert all(r[1]) and r[0] == m[0]
    assert ev.render(x, ev.restore(m, range(len(m)))) == ev.render(x, full)


def test_closure_and_edge_switch():
    assert closure({0}, [(1, 0), (2, 1)]) == {0, 1, 2}
    assert closure({0}, [(1, 0)], use_edges=False) == {0}


def test_greedy_is_feasible_and_never_beats_ilp():
    rng, checked = random.Random(0), 0
    for _ in range(40):
        n = 8
        s, ln = [rng.random() for _ in range(n)], [rng.randint(4, 15) for _ in range(n)]
        edges, M, B = [(1, 0), (4, 3)], [rng.randrange(n)], rng.randint(25, 60)
        g, overflow = greedy(s, ln, edges, M, B)
        best = ilp(s, ln, edges, M, B)
        assert sum(ln[i] for i in g) <= B and closure(g, edges) == set(g)
        if best is None:
            assert overflow
            continue
        checked += 1
        assert set(M) <= set(g) and not overflow
        assert set(M) <= set(best) and closure(best, edges) == set(best)
        assert sum(ln[i] for i in best) <= B
        assert sum(s[i] for i in g) <= sum(s[i] for i in best) + 1e-6
    assert checked > 10


def test_metrics():
    L = loss_matrix(**DEFAULT)
    rows = [dict(y="D", d="A", d_full="D"), dict(y="A", d="A", d_full="A"),
            dict(y="I", d="D", d_full="D"), dict(y="A", d="H", d_full="A")]
    m = summarize(rows, L)
    assert (m["e_UA"], m["e_UD"], m["e_UE"], m["e_IR"]) == (.25, .25, .25, 0)
    assert m["loss"] == (10 + 0 + 2 + 1) / 4
    assert (m["e_comp"], m["e_comp_UA"], m["flip_rate"]) == (.5, .25, .5)


@pytest.mark.model
def test_absp_keeps_floor_rn_words_and_matches_the_notebook_algorithm():
    import torch
    x = generate(6, SPLITS, 2, {"long": 30}, "m")[0]
    absp = ABSP("gpt2", window=200)
    words = x["context"].split()
    for norm in ("normalized", "column_sum"):
        masks, n_tok = absp.compress(x, 0.4, norm)
        assert sum(map(sum, masks)) == int(0.4 * len(words)) and n_tok >= len(words)
    # Re-run the notebook's column-sum algorithm step by step and compare.
    ids, spans = [], []
    for w in words:
        t = absp.tok.encode(" " + w, add_special_tokens=False)
        spans.append((len(ids), len(ids) + len(t)))
        ids.extend(t)
    imp = np.zeros(len(ids))
    for a in range(0, len(ids), 200):
        with torch.no_grad():
            o = absp.model(input_ids=torch.tensor([ids[a:a + 200]]), output_attentions=True)
        imp[a:a + 200] = torch.stack(o.attentions, dim=0).squeeze(1).mean(0).mean(0).numpy().sum(axis=0)
    ref = np.array([imp[a:b].mean() for a, b in spans])
    assert np.allclose(ref, absp.score_words(x, "column_sum")[0], atol=1e-5)
