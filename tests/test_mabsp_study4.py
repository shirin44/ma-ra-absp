import json
import sys
from types import SimpleNamespace

import numpy as np

from maraabsp.experiments import mabsp_study4 as m4
from test_mabsp_study import FakeModel


class FakeDense:
    def scores(self, key, passages, query):
        return [1.0 if "cat" in p else 0.0 for p in passages]


def study():
    f = FakeModel()
    return m4.Study4(f, f, f, FakeDense())


def item(i=0, cluster="n1", n=600):
    sents = [f"Sentence {k} is about the {'cat' if k % 9 == 0 else 'dog'} and more words here." for k in range(n)]
    return {"id": str(i), "cluster": cluster, "sents": sents, "question": "What does the cat do?", "options": ["a", "b", "c", "d"],
            "qtext": "What does the cat do? a b c d", "y": i % 4}


def test_trunc_middle_keeps_ends():
    sents = ["a b c", "d e f", "g h i j"]
    k = m4.trunc_middle(sents, 4)
    assert k == {(0, 0), (0, 1), (2, 2), (2, 3)}
    assert m4.trunc_middle(sents, 100) == {(i, j) for i, s in enumerate(sents) for j in range(len(s.split()))}


def test_fill_units_respects_budget_and_order():
    sents = ["a b", "c d e", "f", "g h i j"]
    units = [[0], [1, 2], [3]]
    k = m4.fill_units(sents, units, [0.1, 0.9, 0.5], 5)
    assert k == {(1, 0), (1, 1), (1, 2), (2, 0)}          # unit 1 (4 words) fits; units 2 and 0 then do not
    assert len(m4.fill_units(sents, units, [1, 1, 1], 3)) <= 3


def test_to_items_excludes_bad_rows_and_clusters_by_text():
    rows = [{"id": 0, "context": "One. Two.", "input": "Q?", "options": ["w", "x", "y", "z"], "answer": ["y"]},
            {"id": 1, "context": "One. Two.", "input": "Q2?", "options": ["w", "x", "y", "z"], "answer": ["q"]},
            {"id": 2, "context": "Other text.", "input": "Q3?", "options": ["w", "x", "y", "z"], "answer": ["w"]}]
    items, bad = m4.to_items(rows)
    assert bad == [1] and [x["y"] for x in items] == [2, 0] and items[0]["cluster"] != items[1]["cluster"]
    assert m4.coa_subset(items + [dict(items[0], id="9")])[0]["id"] in {"0", "2"} and len(m4.coa_subset(items)) == 2


def test_item_has_every_method_within_budget():
    row = study().item(item())
    names = {k.split("@")[0] for k in row["methods"] if "@" in k}
    assert names == set(m4.MAIN_METHODS) and "none" in row["methods"]
    for k, m in row["methods"].items():
        if "@" in k:
            assert m["kept"] <= int(k.split("@")[1]), k
    json.dumps(row)


def test_run_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m4, "git_rev", lambda: "testgit")
    xs = [item(i, f"n{i % 4}", 300 + 50 * (i % 4)) for i in range(12)]
    m4.run(SimpleNamespace(limit=None), study(), xs)
    m4.run(SimpleNamespace(limit=None), study(), xs)               # restart: nothing new
    out = tmp_path / "results/mabsp_study4"
    assert sum(1 for _ in open(out / "main.jsonl")) == 12 and sum(1 for _ in open(out / "coa.jsonl")) == 4 and (out / "done").exists()
    from maraabsp.experiments import mabsp4_report
    monkeypatch.setattr(sys, "argv", ["x", "--dir", str(out)])
    mabsp4_report.main()
    s = json.load(open(out / "report/summary.json"))
    assert set(s["tests"]) == {"H11", "H12", "H13"} and s["novels"] == 4 and np.isfinite(s["cost"]["proxy_market"])


def test_split_long_only_touches_overlong_sentences():
    short = ["one two three", " ".join(["w"] * 400)]
    assert m4.split_long(short) == short
    out = m4.split_long(["a b", " ".join(str(k) for k in range(950))])
    assert out[0] == "a b" and [len(x.split()) for x in out[1:]] == [400, 400, 150]
    assert " ".join(out[1:]).split() == [str(k) for k in range(950)]
