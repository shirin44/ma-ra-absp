import json
import sys
from types import SimpleNamespace

from maraabsp.experiments import mabsp_study2 as m2
from test_mabsp_study import FakeModel, FakeScorer, item


def study():
    f = FakeModel()
    return m2.Study2(f, f, FakeScorer())


def test_sentence_market_respects_budget_cap_and_bids():
    sents = ["a b c d", "e f", "g h i", "j k l m n o"]
    cs = [[0, 1], [2, 3]]
    keep, price = m2.sentence_market(sents, cs, [1.0, 0.0], [1, 2, 9, 9], 6)
    # chunk 0 cap is 3 words: only the 2-word sentence fits; chunk 1 bid 0 still sells at price 0 once chunk 0 is capped
    assert {i for i, _ in keep} >= {1} and 0 not in {i for i, _ in keep}
    assert len(keep) <= 6


def test_every_method_present_within_budget():
    for dom in ("quality", "policy"):
        row = study().item(item(dom))
        names = {k.split("@")[0] for k in row["methods"] if "@" in k}
        assert names == {"absp", "bm25", "question_absp_sent", "market_word", "market_sent_bm25", "market_sent_qabsp"}
        for k, m in row["methods"].items():
            if "@" in k:
                assert m["kept"] <= m2.ev.n_keep(row["words"], float(k.split("@")[1])), k
                assert ("critical_kept" in m) == (dom == "policy")
        json.dumps(row)


def test_run_resumes_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m2, "policy_items", lambda limit: [dict(item("policy"), id=f"p{i}", cluster=f"c{i % 3}") for i in range(6)])
    monkeypatch.setattr(m2, "quality_items", lambda limit: [dict(item(), id=f"q{i}", cluster=f"a{i % 3}", y=i % 4) for i in range(6)])
    monkeypatch.setattr(m2, "git_rev", lambda: "testgit")
    m2.run(SimpleNamespace(limit=2), study())
    m2.run(SimpleNamespace(limit=2), study())
    out = tmp_path / "results/mabsp_study2_debug"
    assert sum(1 for _ in open(out / "quality.jsonl")) == 6 and (out / "done").exists()
    from maraabsp.experiments import mabsp2_report
    monkeypatch.setattr(sys, "argv", ["x", "--dir", str(out)])
    mabsp2_report.main()
    s = json.load(open(out / "report/summary.json"))
    assert set(s["tests"]) == {"H7", "H8"} and all("supported" in t for t in s["tests"].values())


def test_holm():
    from maraabsp.experiments.mabsp2_report import holm
    t = holm({"a": {"p": 0.02}, "b": {"p": 0.04}})
    assert t["a"]["supported"] and t["b"]["supported"]
    t = holm({"a": {"p": 0.03}, "b": {"p": 0.04}})
    assert not t["a"]["supported"] and not t["b"]["supported"]
