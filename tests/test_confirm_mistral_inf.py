import json
from types import SimpleNamespace

from maraabsp.experiments import confirm_mistral_inf as h
from maraabsp.experiments import mabsp_study4 as m4
from maraabsp.experiments.feasibility_quality import chunks
from test_mabsp_study import FakeModel
from test_mabsp_study4 import item, study


def test_run_resume_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mod in (h, m4):
        monkeypatch.setattr(mod, "git_rev", lambda: "testgit")
    xs = [item(i, f"n{i % 4}", 300 + 50 * (i % 4)) for i in range(8)]
    m4.run(SimpleNamespace(limit=None), study(), xs)
    s4 = tmp_path / "results/mabsp_study4"
    bids = {r["id"]: r["bids"] for r in map(json.loads, open(s4 / "main.jsonl"))}
    out = tmp_path / "h19"
    hh = h.H19(FakeModel())
    for _ in range(2):
        h.run(SimpleNamespace(debug=False), hh, xs, bids, out)
    rows = [json.loads(s) for s in open(out / "main.jsonl")]
    assert len(rows) == 8 and (out / "done").exists()
    for r in rows:
        for B in m4.BUDGETS4:
            for m in h.METHODS:
                assert r["methods"][f"{m}@{B}"]["kept"] <= B
    S = h.report(out, s4)
    assert S["n"] == 8 and set(S["H19"]) == {"est", "lo", "hi", "p", "supported"}
    assert S["agreement_with_qwen"]["bm25"] == 1.0                     # same fake decider and same BM25 selection as study 4


def test_bid_mismatch_raises():
    x = item(0)
    try:
        h.H19(FakeModel()).item(x, [0.5] * (len(chunks(x["sents"])) + 1))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
