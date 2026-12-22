import numpy as np

from maraabsp.experiments import market_diagnostics as md
from maraabsp.experiments.feasibility_quality import chunks


def doc(seed=0):
    g = np.random.default_rng(seed)
    sents = [" ".join(["word"] * int(g.integers(5, 40))) + (" cat" if k % 7 == 0 else "") for k in range(300)]
    sents[10] = " ".join(["long"] * 390)          # alone in its chunk, longer than half of it: unselectable
    return sents


def test_structure_flags_overlong_sentence():
    st = md.structure(doc())
    assert 10 in st["bad"] and st["s"] == 390 and st["kmin"] <= st["kmin_full"]


def test_gap_ratio_is_at_most_one_and_report_runs():
    sents = doc(1)
    items = [{"id": str(k), "cluster": "n1", "sents": sents, "qtext": "cat word"} for k in range(3)]
    g = np.random.default_rng(2)
    bids = {x["id"]: list(g.random(len(chunks(sents)))) for x in items}
    S = md.analyse(items, bids)
    assert 0 < S["gap"]["min_ratio"] <= S["gap"]["mean_ratio"] <= 1 + 1e-9
    assert S["unselectable"]["sentences"] >= 1 and S["questions"] == 3
    assert "Optimality gap" in md.report({"toy": S})
