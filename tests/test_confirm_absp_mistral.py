import json
from types import SimpleNamespace

from maraabsp.experiments import baseline_absp as ba
from maraabsp.experiments import confirm_absp_mistral as h
from maraabsp.experiments import confirm_mistral_inf as h19
from maraabsp.experiments import mabsp_study4 as m4
from maraabsp.experiments import mabsp_study5 as m5
from maraabsp.experiments.feasibility_quality import chunks
from test_mabsp_study import FakeModel, FakeScorer
from test_mabsp_study4 import item, study as study4
from test_mabsp_study5 import files, study as study5


def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mod in (ba, h, h19, m4, m5):
        monkeypatch.setattr(mod, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    inf = [item(i, f"n{i % 4}", 2500 + 50 * (i % 4)) for i in range(8)]
    m4.run(SimpleNamespace(limit=None), study4(), inf)
    s4 = tmp_path / "results/mabsp_study4"
    dqa = m5.build_items(files())[0]
    dqa = [dict(x, id=f"{x['id']}-{k}", cluster=f"{x['cluster']}{k % 3}", y=k % 4) for k in range(4) for x in dqa]
    s5 = tmp_path / "s5"
    s5.mkdir()
    lll = {(x["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for x in dqa for B in m5.BUDGETS4}
    m5.run_a(SimpleNamespace(debug=False), s5, dqa, {}, study5(), lll)
    sets = {"infbench": inf, "detectiveqa": dqa}
    ba.run(SimpleNamespace(debug=False), ba.Baseline(FakeModel(), FakeScorer()), sets, tmp_path / "ba")
    b4 = {r["id"]: r["bids"] for r in map(json.loads, open(s4 / "main.jsonl"))}
    h19.run(SimpleNamespace(debug=False), h19.H19(FakeModel()), inf, b4, tmp_path / "h19")
    return sets, s4, s5


def test_run_resume_and_report(tmp_path, monkeypatch):
    sets, s4, s5 = setup(tmp_path, monkeypatch)
    bids = {r["id"]: r["bids"] for r in map(json.loads, open(s5 / "main_a.jsonl"))}
    out = tmp_path / "h20"
    r = h.Run(FakeModel(), FakeScorer())
    for _ in range(2):                                                      # a restart adds nothing
        h.run(SimpleNamespace(debug=False), r, sets, bids, out)
    for n, xs in sets.items():
        rows = [json.loads(s) for s in open(out / f"{n}.jsonl")]
        assert len(rows) == len(xs)
        for q in rows:
            for B in m4.BUDGETS4:
                assert q["methods"][f"absp@{B}"]["kept"] <= B
                assert (f"market_r@{B}" in q["methods"]) == (n == "detectiveqa")
    assert (out / "done").exists()
    S = h.report(out, tmp_path / "h19", s4, s5, tmp_path / "ba")
    assert S["detectiveqa"]["test"]["name"] == "H20" and S["infbench"]["test"]["name"] == "H21"
    assert S["infbench"]["n"] == 8 and S["detectiveqa"]["n"] == len(sets["detectiveqa"])
    assert S["infbench"]["agreement_with_qwen"]["absp"] == 1.0              # same fake decider and same ABSP selection
    assert set(S["detectiveqa"]["clue_recall"]) == {"absp", "market_r"}


def test_holm():
    assert h.holm({"a": 0.01, "b": 0.04}) == {"a": True, "b": True}
    assert h.holm({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}
    assert h.holm({"a": 0.001, "b": 0.06}) == {"a": True, "b": False}


def test_bid_mismatch_raises(tmp_path, monkeypatch):
    x = m5.build_items(files())[0][0]
    try:
        h.Run(FakeModel(), FakeScorer()).item(x, True, [0.5] * (len(chunks(x["sents"])) + 1))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
