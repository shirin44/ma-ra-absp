import json
from types import SimpleNamespace

from maraabsp.experiments import confirm_hybrid as ch
from maraabsp.experiments import mabsp_study4 as m4
from maraabsp.experiments.feasibility_quality import chunks
from test_mabsp_study import FakeModel
from test_mabsp_study4 import FakeDense, item, study
from test_mabsp_study5 import FakeReranker


def test_run_resume_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mod in (ch, m4):
        monkeypatch.setattr(mod, "git_rev", lambda: "testgit")
    xs = [item(i, f"n{i % 4}", 300 + 50 * (i % 4)) for i in range(8)]
    m4.run(SimpleNamespace(limit=None), study(), xs)                         # study 4 rows with stored bids
    s4 = tmp_path / "results/mabsp_study4"
    bids = {r["id"]: r["bids"] for r in map(json.loads, open(s4 / "main.jsonl"))}
    out = tmp_path / "ch"
    cf = ch.Confirm(FakeModel(), FakeDense(), FakeReranker())
    for _ in range(2):
        ch.run(SimpleNamespace(debug=False), cf, xs, bids, out)
    rows = [json.loads(s) for s in open(out / "main.jsonl")]
    assert len(rows) == 8 and (out / "done").exists()
    for r in rows:
        for B in m4.BUDGETS4:
            for m in ch.METHODS:
                assert r["methods"][f"{m}@{B}"]["kept"] <= B
    S = ch.report(out, s4)
    assert S["n"] == 8 and set(S["H18"]) == {"est", "lo", "hi", "p", "supported"}
    assert S["market_r_agrees_with_study4"] > 0.9


def test_bid_mismatch_raises():
    x = item(0)
    cf = ch.Confirm(FakeModel(), FakeDense(), FakeReranker())
    try:
        cf.item(x, [0.5] * (len(chunks(x["sents"])) + 1))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
