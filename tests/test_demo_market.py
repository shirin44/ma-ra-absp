import importlib.util
import pathlib

import numpy as np

from maraabsp.experiments.feasibility_quality import chunks

spec = importlib.util.spec_from_file_location("demo_market", pathlib.Path(__file__).parents[1] / "scripts/demo_market.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def item():
    sents = [f"Sentence {k} mentions lemon {'lemon lemon' if k % 11 == 0 else 'garden'} and other words here." for k in range(900)]
    return {"id": "t", "sents": sents, "para_of": [k // 3 for k in range(900)], "clues": [0, 33], "answer_para": 66,
            "question": "Who is Lemon?", "options": ["a", "b", "c", "d"], "qtext": "Who is Lemon? a b c d", "y": 3}


def test_walk_respects_budget_and_caps(capsys):
    x = item()
    bids = list(np.random.default_rng(0).random(len(chunks(x["sents"]))))
    kept, cs = demo.walk(x, bids, 2000, "test")
    assert len(kept) <= 2000 and len(cs) == len(bids)
    per = {}
    cof = {i: ci for ci, c in enumerate(cs) for i in c}
    for i, _ in kept:
        per[cof[i]] = per.get(cof[i], 0) + 1
    for c, n in per.items():
        assert n <= 0.5 * sum(len(x["sents"][i].split()) for i in cs[c])
    assert "STEP 5" in capsys.readouterr().out


def test_paper_example_rule_requires_rounding_safety():
    from maraabsp.experiments import paper_study5 as p
    x = item()
    n = len(chunks(x["sents"]))
    meth = {"market@2000": {"pred": 3, "clues_kept": 1}, "bm25@2000": {"pred": 0, "clues_kept": 0},
            "longllmlingua@2000": {"pred": 0}, "none": {"pred": 0}}
    zero = {"id": "t", "source": "h", "y": 3, "methods": meth, "bids": [0.0] * n}
    good = {**zero, "bids": [0.5] * n}
    assert p.pick_example([zero], None) is zero                 # old rule only
    assert p.pick_example([zero], {"t": x}) is None              # all-zero bids: a recomputed selection is not reliable
    assert p.pick_example([good], {"t": x}) is good
