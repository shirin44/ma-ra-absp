import json
import sys
from types import SimpleNamespace

from maraabsp.experiments import mabsp_study3 as m3
from test_mabsp_study import FakeModel, FakeScorer, item


def study():
    f = FakeModel()
    return m3.Study3(f, f, FakeScorer())


def test_market_respects_budget_cap_and_taken():
    sents = ["a b c d", "e f", "g h i", "j k l m n o"]
    cs = [[0, 1], [2, 3]]
    d = {0: {0: 1.0, 1: 2.0}, 1: {2: 9.0, 3: 9.0}}
    keep, used = m3.market(sents, cs, d, 6)
    assert sum(len(sents[i].split()) for i in keep) <= 6 and 3 not in keep      # sentence 3 exceeds chunk 1's cap of 4.5 words
    keep2, _ = m3.market(sents, cs, d, 10, taken=keep, used=used)
    assert not keep & keep2


def test_item_methods_budgets_and_margin():
    for dom in ("quality", "policy"):
        row = study().item(item(dom))
        names = {k.split("@")[0] for k in row["methods"] if "@" in k}
        assert names == {"one_round", "bm25", "two_round", "two_round_norebid", "round1"}
        for k, m in row["methods"].items():
            if "@" in k and not k.startswith("round1"):
                assert m["kept"] <= m3.ev.n_keep(row["words"], float(k.split("@")[1])), k
            if k.startswith("round1"):
                assert 0 <= m["margin"] <= 1
        json.dumps(row)


def test_split_is_deterministic_and_disjoint():
    arts = [{"article_id": str(i)} for i in range(150)]
    a, b = m3.split_train(arts), m3.split_train(arts)
    assert a == b and len(a[0]) == 50 and len(a[1]) == 100 and not a[0] & a[1] and "0" in a[0]


def test_run_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = lambda p: [dict(item(), id=f"{p}{i}", cluster=f"a{i % 3}", y=i % 4) for i in range(6)]
    pz = lambda p: [dict(item("policy"), id=f"{p}{i}", cluster=f"c{i % 3}", y=i % 3) for i in range(6)]
    monkeypatch.setattr(m3, "quality_items", lambda limit: {"quality_tune": q("qt"), "quality_test": q("qx")})
    monkeypatch.setattr(m3, "policy_items", lambda limit: {"policy_tune": pz("pt"), "policy_test": pz("px")})
    monkeypatch.setattr(m3, "git_rev", lambda: "testgit")
    m3.run(SimpleNamespace(limit=2), study())
    m3.run(SimpleNamespace(limit=2), study())
    out = tmp_path / "results/mabsp_study3_debug"
    assert sum(1 for _ in open(out / "quality_test.jsonl")) == 6 and (out / "done").exists()
    from maraabsp.experiments import mabsp3_report
    monkeypatch.setattr(sys, "argv", ["x", "--dir", str(out)])
    mabsp3_report.main()
    s = json.load(open(out / "report/summary.json"))
    assert set(s["tests"]) == {"H9", "H10"} and s["tau"]["quality"] in mabsp3_report.TAUS


def test_adaptive_extremes_equal_one_and_two_round():
    from maraabsp.experiments import mabsp3_report as r
    rows = [{"y": 0, "methods": {**{f"round1@{b}": {"margin": 0.3} for b in r.BUDGETS},
                                  **{f"one_round@{b}": {"pred": 0} for b in r.BUDGETS}, **{f"two_round@{b}": {"pred": 1} for b in r.BUDGETS}}}]
    assert r.adaptive(rows, 0.0)[0] == 1.0 and r.adaptive(rows, 1.01)[0] == 0.0
