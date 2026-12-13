import json
from types import SimpleNamespace

import numpy as np

from maraabsp.experiments import explore_extra as xx
from maraabsp.experiments import explore_rr as ex
from maraabsp.experiments import mabsp_study5 as m5
from maraabsp.experiments.feasibility_quality import chunks
from test_mabsp_study import FakeModel
from test_mabsp_study5 import FakeReranker, files, study


def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mod in (ex, xx, m5):
        monkeypatch.setattr(mod, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    items, bad = m5.build_items(files())
    s5 = tmp_path / "s5"
    s5.mkdir()
    lll = {(y["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for y in items for B in m5.BUDGETS4}
    m5.run_a(SimpleNamespace(debug=False), s5, items, bad, study(), lll)
    rr_out = tmp_path / "rr"
    bids = {r["id"]: r["bids"] for r in map(json.loads, open(s5 / "main_a.jsonl"))}
    ex.run(SimpleNamespace(debug=False), ex.Explore(FakeModel(), FakeReranker()), items, bids, rr_out)
    rr = {r["id"]: r["rr"] for r in map(json.loads, open(rr_out / "main.jsonl"))}
    return items, s5, rr_out, bids, rr


def test_hybrid_starts_with_given_selection_and_fits():
    x = m5.build_items(files())[0][0]
    ps = chunks(x["sents"], xx.PASSAGE_WORDS)
    half = {(0, j) for j in range(len(x["sents"][0].split()))}
    sel = xx.hybrid_sel(x, half, ps, list(np.linspace(1, 0, len(ps))), 200)
    assert half <= sel and len(sel) <= 200 and len(sel) > len(half)


def test_run_resume_and_report(tmp_path, monkeypatch):
    items, s5, rr_out, bids, rr = setup(tmp_path, monkeypatch)
    out = tmp_path / "extra"
    e = xx.Extra(FakeModel(), FakeModel())
    for _ in range(2):
        xx.run(SimpleNamespace(debug=False), e, items, bids, rr, out)
    rows = [json.loads(s) for s in open(out / "main.jsonl")]
    assert len(rows) == 3 and (out / "done").exists()
    for r in rows:
        for B in m5.BUDGETS4:
            for m in xx.METHODS:
                assert r["methods"][f"{m}@{B}"]["kept"] <= B
    S = xx.report(out, s5, rr_out)
    assert S["n"] == 3 and "hybrid - dense_rerank" in S["diff"]
