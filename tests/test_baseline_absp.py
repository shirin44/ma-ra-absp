import json
from types import SimpleNamespace

import numpy as np

from maraabsp.experiments import baseline_absp as ba
from maraabsp.experiments import mabsp_study4 as m4
from maraabsp.experiments import mabsp_study5 as m5
from test_mabsp_study import FakeModel, FakeScorer
from test_mabsp_study4 import item, study as study4
from test_mabsp_study5 import files, study as study5


def test_absp_select_keeps_top_words_within_budget():
    sents = ["a b c", "d e", "f g h i"]
    sc = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.0, 0.6, 0.5]
    kept = ba.absp_select(sents, sc, 4)
    assert kept == {(0, 1), (1, 0), (2, 0), (2, 2)}
    assert ba.absp_select(sents, sc, 100) == {(i, j) for i, s in enumerate(sents) for j in range(len(s.split()))}


class CountingScorer(FakeScorer):
    calls = 0

    def plain(self, words):
        CountingScorer.calls += 1
        return super().plain(words)


def test_run_resume_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mod in (ba, m4, m5):
        monkeypatch.setattr(mod, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    inf = [item(i, f"n{i % 4}", 2500 + 50 * (i % 4)) for i in range(8)]
    m4.run(SimpleNamespace(limit=None), study4(), inf)
    dqa = m5.build_items(files())[0]
    dqa = [dict(x, id=f"{x['id']}-{k}", cluster=f"{x['cluster']}{k % 3}", y=k % 4) for k in range(4) for x in dqa]
    s5 = tmp_path / "s5"
    s5.mkdir()
    lll = {(x["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for x in dqa for B in m5.BUDGETS4}
    m5.run_a(SimpleNamespace(debug=False), s5, dqa, {}, study5(), lll)
    out = tmp_path / "ba"
    CountingScorer.calls = 0
    bl = ba.Baseline(FakeModel(), CountingScorer())
    for _ in range(2):                                                      # a restart adds nothing
        ba.run(SimpleNamespace(debug=False), bl, {"infbench": inf, "detectiveqa": dqa}, out)
    texts = lambda xs: len({" ".join(x["sents"]) for x in xs})
    assert CountingScorer.calls == texts(inf) + texts(dqa)                  # each distinct novel text is scored once
    for name, xs in (("infbench", inf), ("detectiveqa", dqa)):
        rows = [json.loads(s) for s in open(out / f"{name}.jsonl")]
        assert len(rows) == len(xs)
        for r in rows:
            for B in m4.BUDGETS4:
                assert r["methods"][f"absp@{B}"]["kept"] <= B
    assert "clues_kept" in rows[0]["methods"]["absp@2000"] and (out / "done").exists()
    S = ba.report(out, tmp_path / "results/mabsp_study4", s5)
    assert S["infbench"]["n"] == 8 and "market - absp" in S["infbench"]["diff"]
    assert S["detectiveqa"]["n"] == len(dqa) and "dense_rerank - absp" in S["detectiveqa"]["diff"]
    assert np.isfinite(S["detectiveqa"]["clue_recall_market_minus_absp"][0])
