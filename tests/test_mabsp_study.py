import json
from types import SimpleNamespace

import numpy as np

from maraabsp.experiments import mabsp_study as ms


class FakeModel:
    def chat(self, s, u):
        return u

    def choose(self, text, labels):
        lp = [-3.0] * len(labels)
        lp[0 if ("cat" in text or len(labels) != 2) else 1] = -0.1
        return {"logp": lp, "tokens": len(text.split())}

    def score(self, evidence, query):
        return {"logp": [-0.1, -2.0, -3.0], "tokens": len(evidence.split())}

    def generate(self, text, n):
        return {"text": "a note", "tokens_in": 10, "tokens_out": 2, "hit_cap": False}


class FakeScorer:
    def plain(self, words):
        return np.arange(len(words), dtype=float), len(words)

    def question(self, words, q):
        return np.array([1.0 if "cat" in w else 0.1 for w in words]), len(words)

    def word_scores(self, words):
        return np.ones(len(words)), len(words)


def item(domain="quality"):
    sents = [f"Sentence {i} is about the {'cat' if i % 9 == 0 else 'dog'} and more words here." for i in range(150)]
    x = {"id": "i1", "cluster": "c1", "domain": domain, "sents": sents, "idx": ms.flat_index(sents), "full": " ".join(sents),
         "question": "What does the cat do?", "options": ["a", "b", "c", "d"], "qtext": "What does the cat do? a b c d", "y": 0,
         "critical": [0, 9] if domain == "policy" else [], "query": "q"}
    return x


def study():
    f = FakeModel()
    return ms.Study(f, f, f, FakeScorer(), FakeScorer())


def test_every_method_and_budget_is_present_and_within_budget():
    for dom in ("quality", "policy"):
        x = item(dom)
        row = study().item(x)
        n = row["words"]
        names = {k.split("@")[0] for k in row["methods"] if "@" in k}
        assert names == {"absp", "question_absp", "llmlingua2", "bm25", "market_1round", "market_2round", "market_2round_0.5b"}
        for k, m in row["methods"].items():
            if "@" in k:
                r = float(k.split("@")[1])
                assert m["kept"] <= ms.ev.n_keep(n, r), k
                assert ("critical_kept" in m) == (dom == "policy")
        json.dumps(row)


def test_coa_row():
    row = study().coa(item())
    assert row["methods"]["chain_of_agents"]["workers"] >= 1


def test_run_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ms, "policy_items", lambda limit: [dict(item("policy"), id=f"p{i}") for i in range(2)])
    monkeypatch.setattr(ms, "quality_items", lambda limit: [dict(item(), id=f"q{i}") for i in range(2)])
    monkeypatch.setattr(ms, "git_rev", lambda: "test")
    ms.run(SimpleNamespace(limit=2), study())
    ms.run(SimpleNamespace(limit=2), study())
    out = tmp_path / "results/mabsp_study_debug"
    assert sum(1 for _ in open(out / "policy.jsonl")) == 2 and (out / "done").exists()


def test_report_runs_on_stand_in_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ms, "policy_items", lambda limit: [dict(item("policy"), id=f"p{i}", cluster=f"c{i % 3}") for i in range(6)])
    monkeypatch.setattr(ms, "quality_items", lambda limit: [dict(item(), id=f"q{i}", cluster=f"a{i % 3}", y=i % 4) for i in range(6)])
    monkeypatch.setattr(ms, "git_rev", lambda: "testgit")
    ms.run(SimpleNamespace(limit=2), study())
    import sys
    from maraabsp.experiments import mabsp_report
    monkeypatch.setattr(sys, "argv", ["x", "--dir", str(tmp_path / "results/mabsp_study_debug")])
    mabsp_report.main()
    s = json.load(open(tmp_path / "results/mabsp_study_debug/report/summary.json"))
    assert set(s["tests"]) == {"H4", "H5", "H6", "credit_vs_question_absp"}
    assert (tmp_path / "results/mabsp_study_debug/report/fig_mabsp_budgets.png").exists()
