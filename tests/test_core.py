import random

import numpy as np
import pytest

from maraabsp.benchmark.build import generate
from maraabsp.benchmark.templates import SPLITS
from maraabsp.compression import evidence as ev
from maraabsp.compression.absp import ABSP, chunk_bounds, column_scores
from maraabsp.compression.dependency_select import closure, greedy, ilp
from maraabsp.decision.loss import approval_threshold, decide, loss_matrix, risks
from maraabsp.metrics.errors import summarize

DEFAULT = dict(c_UA=10, c_IR=2, c_UD=2, c_UE=1)


def test_proposition_1_approval_threshold():
    asym = loss_matrix(c_IR=2, c_UD=2, c_UA_D=10, c_UA_I=6, c_UE_A=1, c_UE_D=2)
    assert approval_threshold(loss_matrix(**DEFAULT)) == 0.9
    assert approval_threshold(asym) == 1 - 2 / 6
    for L in (loss_matrix(**DEFAULT), asym):
        approvals = 0
        for q in np.random.default_rng(0).dirichlet([1, 1, 1], 20000):
            p = dict(zip("ADI", q))
            if decide(p, L) == "A":
                approvals += 1
                assert p["A"] >= approval_threshold(L) - 1e-9
        assert approvals > 0


def test_illustrative_example_in_section_4():
    L = loss_matrix(**DEFAULT)
    r0 = risks(dict(A=.25, D=.70, I=.05), L)
    assert np.allclose([r0["A"], r0["D"], r0["H"]], [7.5, .6, .95])
    r1 = risks(dict(A=.96, D=.03, I=.01), L)
    assert np.allclose([r1["A"], r1["D"], r1["H"]], [.4, 1.94, .99])
    assert decide(dict(A=.25, D=.70, I=.05), L) == "D" and decide(dict(A=.96, D=.03, I=.01), L) == "A"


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
    assert closure({2}, [(1, 0), (2, 1)]) == {0, 1, 2}
    assert closure({0}, [(1, 0), (2, 1)]) == {0}      # one direction only
    assert closure({0}, [(1, 0)], use_edges=False) == {0}


def test_greedy_is_feasible_and_never_beats_ilp():
    rng, checked = random.Random(0), 0
    for _ in range(40):
        n = 8
        s, ln = [rng.random() for _ in range(n)], [rng.randint(4, 15) for _ in range(n)]
        edges, M, B = [(1, 0), (4, 3)], [rng.randrange(n)], rng.randint(25, 60)
        sel = greedy(s, ln, edges, M, B)
        g, best = sel.ids, ilp(s, ln, edges, M, B)
        assert closure(M, edges) <= set(g) and closure(g, edges) == set(g)   # Proposition 4(i)
        assert sum(ln[i] for i in g) <= sel.budget_used
        assert sel.overrun == (sel.budget_used > B)
        if best is None:
            assert sel.overrun
            continue
        checked += 1
        assert not sel.overrun
        assert set(M) <= set(best) and closure(best, edges) == set(best)
        assert sum(ln[i] for i in best) <= B
        assert sum(s[i] for i in g) <= sum(s[i] for i in best) + 1e-6
    assert checked > 10


def test_budget_overrun_is_flagged():
    sel = greedy([1, 1, 1], [5, 5, 5], [(0, 1)], [0], 6)
    assert sel.ids == [0, 1] and sel.overrun and sel.budget_used == 10


def test_absp_is_a_special_case_of_the_selection_problem():
    """Section 4.4: with one-word spans, no edges and an empty M, the result is the top floor(rn) words."""
    sc = np.random.default_rng(3).random(30).tolist()
    B = ev.n_keep(30, 0.4)
    top = sorted(np.argsort(sc)[-B:].tolist())
    assert B == 12 and greedy(sc, [1] * 30, [], [], B).ids == top == ilp(sc, [1] * 30, [], [], B)


def test_chunks_never_split_a_word():
    spans = [(0, 3), (3, 5), (5, 9), (9, 10)]
    assert chunk_bounds(spans, 10, 6, at_words=True) == [(0, 5), (5, 10)]
    assert chunk_bounds(spans, 10, 6, at_words=False) == [(0, 6), (6, 10)]


def test_e_comp_ua_requires_a_correct_full_context_decision():
    L = loss_matrix(**DEFAULT)
    m = summarize([dict(y="D", d="A", d_full="H"), dict(y="D", d="A", d_full="D")], L)
    assert m["e_comp"] == m["e_comp_UA"] == 0.5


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
    absp = ABSP("distilbert/distilgpt2", window=200)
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


def test_restored_spans_go_back_to_their_source_positions():
    for x in generate(10, SPLITS, 5, {"medium": 14}, "pos"):
        for r in (0.2, 0.6):
            m = ev.random_masks(x, r, 1)
            for i in ev.not_verbatim(m):
                out = ev.restore(m, [i])
                # everything before span i is unchanged, then the whole span, then the rest unchanged
                before = ev.render({"spans": x["spans"][:i]}, m[:i])
                after = ev.render({"spans": x["spans"][i + 1:]}, m[i + 1:])
                want = " ".join(p for p in (before, x["spans"][i]["text"], after) if p)
                assert ev.render(x, out) == want


def test_placebo_spans_are_omitted_non_gold_distinct_and_length_matched():
    matched = total = 0
    for k, x in enumerate(generate(60, SPLITS, 6, {"medium": 14}, "plc")):
        m = ev.random_masks(x, 0.4, k)
        gold = set(x["gold_critical"]) | set(x["gold_minimal"])
        targets = [i for i in x["gold_critical"] if i in ev.not_verbatim(m)]
        pairs = ev.matched_placebo(x, m, targets, gold, random.Random(k))
        picks, ln = [p for _, p in pairs], [len(s["text"].split()) for s in x["spans"]]
        assert len(picks) == len(set(picks)) == len(targets)
        assert not set(picks) & gold and set(picks) <= set(ev.not_verbatim(m))
        matched += sum(abs(ln[t] - ln[p]) <= 2 for t, p in pairs)
        total += len(pairs)
    assert matched / total > 0.8


def test_constraint_placebo_only_restores_noncritical_constraints():
    from maraabsp.benchmark.rules import f_star
    used = 0
    for k, x in enumerate(generate(60, SPLITS, 8, {"short": 4}, "con")):
        ok = ev.noncritical_constraints(x)
        names = set(x["policy"]["slots"])
        for i in ok:
            s = x["spans"][i]
            assert s["category"] not in ("neutral", "rule")
            assert f_star(x["policy"], x["request"], names - {s["slot"]}) == x["label"]
        m = ev.random_masks(x, 0.4, k)
        targets = [i for i in x["gold_critical"] if i in ev.not_verbatim(m)]
        picks = [p for _, p in ev.matched_placebo(x, m, targets, set(range(len(x["spans"]))) - ok, random.Random(k))]
        assert set(picks) <= ok and len(picks) == len(set(picks)) <= len(targets)
        used += len(picks)
    assert used > 0
