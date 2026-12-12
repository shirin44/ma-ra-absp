import json
from types import SimpleNamespace

from maraabsp.experiments import mabsp_study5 as m5
from test_mabsp_study import FakeModel


class FakeDense:
    def scores(self, key, passages, query):
        return [1.0 if "cat" in p else 0.0 for p in passages]


class FakeReranker:
    def scores(self, query, passages):
        return [float(len(p)) for p in passages]


def study():
    f = FakeModel()
    return m5.Study5(f, f, FakeDense(), FakeReranker())


def novel(n=400):
    return "\n".join(f"[{k + 1}] Paragraph {k} has the {'cat' if k % 7 == 0 else 'dog'}. It goes on with more words here." for k in range(n))


def files():
    q = lambda t, a="B", cp=(3, 8, -1, 9999): {"question": t, "options": {"A": " w", "B": "x ", "C": "y", "D": "z"}, "answer": a,
                                                "clue_position": list(cp), "answer_position": 12}
    return {"novel_data_en/100-t-a.txt": novel(), "novel_data_en/101-t-b.txt": novel(300),
            "anno_data_en/human_anno/100.json": json.dumps([{"novel_id": 100, "questions": [q("Q1?"), q("Q2?", "E")]}]),
            "anno_data_en/human_anno/149.json": json.dumps([{"novel_id": 101, "questions": [q("Moved?")]}]),
            "anno_data_en/AIsup_anno/100.json": json.dumps([{"novel_id": 100, "questions": [q("Q1?"), q("Q3?")]}]),
            "anno_data_en/AIsup_anno/101.json": json.dumps([{"novel_id": "101", "questions": [q("Q4?", "C")]}])}


def test_paragraphs_and_units():
    assert m5.paragraphs("[1] One. Two.\ncontinued\n[2] Three.") == ["One. Two. continued", "Three."]
    sents, para_of = m5.novel_units(["One. Two.", "", "Three."])
    assert sents == ["One.", "Two.", "Three."] and para_of == [0, 0, 2]


def test_build_items_rules():
    items, bad = m5.build_items(files())
    assert [x["id"] for x in items] == ["100-h0", "100-a1", "101-a0"]
    assert bad == {"answer": ["100-h1"], "novel_id": ["149-h0"], "duplicate": ["100-a0"]}
    x = items[0]
    assert x["y"] == 1 and x["options"] == ["w", "x", "y", "z"] and x["clues"] == [2, 7] and x["answer_para"] == 11
    assert items[2]["cluster"] == "101" and len(x["sents"]) == len(x["para_of"])


def test_clue_cover():
    x = {"sents": ["a b", "c d", "e f g h"], "para_of": [0, 0, 1], "clues": [0, 1], "answer_para": 1}
    assert m5.clue_cover(x, {(0, 0), (0, 1)}) == (1, False)       # paragraph 0: 2 of 4 words (half) -> kept
    assert m5.clue_cover(x, {(2, 0)}) == (0, False)
    assert m5.clue_cover(x, {(2, 0), (2, 1)}) == (1, True)
    assert m5.cut_words("a b c", 2) == ("a b", True)


def test_item_methods_budgets_and_clues():
    x = m5.build_items(files())[0][0]
    lll = {(x["id"], B): {"text": "cat " * (B + 5), "compressed_tokens": B} for B in m5.BUDGETS4}
    row = study().item(x, m5.METHODS_A, lll)
    names = {k.split("@")[0] for k in row["methods"] if "@" in k}
    assert names == set(m5.METHODS_A) | {"longllmlingua"} and "none" in row["methods"]
    for k, m in row["methods"].items():
        if "@" in k:
            assert m["kept"] <= int(k.split("@")[1]), k
            if k.split("@")[0] in m5.EXTRACTIVE:
                assert 0 <= m["clues_kept"] <= row["clues"]
    assert row["methods"]["longllmlingua@2000"]["cut"]
    json.dumps(row)


def test_nocap_differs_from_market_only_by_cap():
    from maraabsp.experiments.mabsp_study2 import sentence_market
    sents = ["cat " * 50] * 4 + ["dog " * 50] * 4
    cs = [[0, 1, 2, 3], [4, 5, 6, 7]]
    k1, _ = sentence_market(sents, cs, [0.9, 0.1], [1.0] * 8, 150)
    k2, _ = sentence_market(sents, cs, [0.9, 0.1], [1.0] * 8, 150, cap=1.0)
    assert {i for i, _ in k1} == {0, 1, 4} and {i for i, _ in k2} == {0, 1, 2}


def test_runs_resume_and_lll_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m5, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    items, bad = m5.build_items(files())
    lll = {(x["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for x in items for B in m5.BUDGETS4}
    a = SimpleNamespace(debug=False)
    out = tmp_path / "out"
    out.mkdir()
    for _ in range(2):                                            # a restart adds nothing
        m5.run_a(a, out, items, bad, study(), lll)
        m5.run_b(a, out, items, study())
    assert sum(1 for _ in open(out / "main_a.jsonl")) == 3 and sum(1 for _ in open(out / "main_b.jsonl")) == 3
    assert (out / "done_a").exists() and (out / "done_b").exists()
    m5.lll_inputs(items, tmp_path / "lll")
    assert sum(1 for _ in open(tmp_path / "lll/novels.jsonl")) == 2 and sum(1 for _ in open(tmp_path / "lll/questions.jsonl")) == 3
    assert m5.first_per_novel(items)[1]["id"] == "101-a0"


def test_report_runs(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from maraabsp.experiments import mabsp5_report
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m5, "git_rev", lambda: "testgit")
    monkeypatch.setattr(m5, "MANIFEST", str(tmp_path / "man.json"))
    json.dump({"revision": "r", "files": {}}, open(tmp_path / "man.json", "w"))
    items = m5.build_items(files())[0]
    items = [dict(x, id=f"{x['id']}-{k}", cluster=f"{x['cluster']}{k % 3}", source="ha"[k % 2], y=k % 4) for k in range(4) for x in items]
    lll = {(x["id"], B): {"text": "word " * 10, "compressed_tokens": 10} for x in items for B in m5.BUDGETS4}
    out = tmp_path / "out"
    out.mkdir()
    m5.run_a(SimpleNamespace(debug=False), out, items, {}, study(), lll)
    m5.run_b(SimpleNamespace(debug=False), out, items, study())
    monkeypatch.setattr(sys, "argv", ["x", "--dir", str(out)])
    mabsp5_report.main()
    s = json.load(open(out / "report/summary.json"))
    assert set(s["a"]["tests"]) == {"H14", "H15", "H16"} and set(s["a"]["mechanism"]) == {"M1", "M2", "M3"} and "H17" in s["b"]["tests"]
    assert s["a"]["novels"] == 6 and np.isfinite(s["a"]["cost"]["proxy_market"])


def test_amendment1_restart_compresses_only_missing_questions(tmp_path):
    items = [{"id": f"q{i}"} for i in range(4)]
    todo, lp = m5.lll_todo(tmp_path, items)
    assert [x["id"] for x in todo] == ["q0", "q1", "q2", "q3"] and lp.name == "lll.jsonl"
    with open(tmp_path / "main_a.jsonl", "w") as f:
        for i in (0, 1):
            f.write(json.dumps({"id": f"q{i}"}) + "\n")
    todo, lp = m5.lll_todo(tmp_path, items)
    assert [x["id"] for x in todo] == ["q2", "q3"] and lp.name == "lll_resume.jsonl"
