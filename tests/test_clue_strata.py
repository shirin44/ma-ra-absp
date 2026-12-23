import json

from maraabsp.experiments import clue_strata as cs
from maraabsp.experiments.mabsp_study4 import BUDGETS4


def row(i, clues, right):
    m = {f"{k}@{b}": {"pred": 0 if right.get(k, False) else 1, "clues_kept": 1} for k in cs.METHODS for b in BUDGETS4}
    return {"id": str(i), "cluster": f"n{i % 5}", "y": 0, "clues": clues, "methods": m}


def test_strata_and_report(tmp_path):
    rows = [row(i, c, {"market": c >= 8, "dense_rerank": c < 8, "bids_only": True}) for i, c in enumerate([2, 3, 4, 5, 6, 7, 8, 9, 12, 15] * 3)]
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    S = cs.main(p, tmp_path / "out")
    assert [cs.stratum(c) for c in (2, 4, 5, 7, 8, 21)] == [0, 0, 1, 1, 2, 2]
    d = S["market - dense_rerank"]
    assert d["2-4 clues"][0] == -100 and d["8+ clues"][0] == 100 and d["top - bottom"][0] == 200
    assert sum(T["n"] for T in S["strata"].values()) == len(rows)
