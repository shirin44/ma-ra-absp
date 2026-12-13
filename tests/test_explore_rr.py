import json
from types import SimpleNamespace

import numpy as np

from maraabsp.experiments import explore_rr as ex
from maraabsp.experiments import mabsp_study5 as m5
from maraabsp.experiments.feasibility_quality import chunks
from test_mabsp_study import FakeModel
from test_mabsp_study5 import FakeReranker, files, study


class UnitReranker:
    def scores(self, query, passages):
        return [1 / (1 + np.exp(-0.01 * len(p))) for p in passages]


def test_to_unit():
    assert np.allclose(ex.to_unit([0.2, 0.9]), [0.2, 0.9])
    assert np.allclose(ex.to_unit([0.0]), [0.0])
    assert np.allclose(ex.to_unit([-2.0, 3.0]), 1 / (1 + np.exp(-np.array([-2.0, 3.0]))))


def test_run_resume_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ex, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    items, bad = m5.build_items(files())
    s5 = tmp_path / "s5"
    s5.mkdir()
    lll = {(x["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for x in items for B in m5.BUDGETS4}
    m5.run_a(SimpleNamespace(debug=False), s5, items, bad, study(), lll)
    bids = {r["id"]: r["bids"] for r in map(json.loads, open(s5 / "main_a.jsonl"))}
    for rr in (FakeReranker(), UnitReranker()):
        out = tmp_path / ("out_" + type(rr).__name__)
        e = ex.Explore(FakeModel(), rr)
        for _ in range(2):                                     # a restart adds nothing
            ex.run(SimpleNamespace(debug=False), e, items, bids, out)
        rows = [json.loads(s) for s in open(out / "main.jsonl")]
        assert len(rows) == 3 and (out / "done").exists()
        for r in rows:
            assert all(0 <= v <= 1 for v in r["rr"])
            for B in m5.BUDGETS4:
                for m in ex.METHODS:
                    assert r["methods"][f"{m}@{B}"]["kept"] <= B
        S = ex.report(out, s5)
        assert S["n"] == 3 and "market_rr - dense_rerank" in S["diff"] and (out / "REPORT.md").exists()


def test_bid_count_mismatch_raises():
    x = m5.build_items(files())[0][0]
    e = ex.Explore(FakeModel(), FakeReranker())
    try:
        e.item(x, [0.5] * (len(chunks(x["sents"])) + 1))
    except ValueError:
        return
    raise AssertionError("expected a ValueError")
