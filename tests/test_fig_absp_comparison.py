"""The forest plot's six values come from the committed summaries and rows, and match the report's numbers."""
import json
import pathlib

import pytest

from maraabsp.experiments import fig_absp_comparison as fa

R = pathlib.Path("results")
pytestmark = pytest.mark.skipif(not (R / "baseline_absp/summary.json").exists(), reason="needs the committed results")


def test_values_match_sources_and_report(tmp_path):
    C = {(p, m): v for p, _n, m, v, _s, _st in fa.comparisons(R)}
    expect = {("InfiniteBench", "absp"): (27.1, 21.4, 33.0), ("InfiniteBench", "bm25"): (6.6, 2.6, 10.7),
              ("InfiniteBench", "dense_rerank"): (0.0, -3.6, 3.5), ("DetectiveQA", "absp"): (18.4, 14.9, 22.0),
              ("DetectiveQA", "bm25"): (6.2, 3.5, 9.1), ("DetectiveQA", "dense_rerank"): (-1.9, -4.3, 0.7)}
    assert set(C) == set(expect)
    for k, e in expect.items():
        assert [round(x, 1) + 0.0 for x in C[k]] == list(e), k
        assert C[k][1] <= C[k][0] <= C[k][2]
    fa.main(R, tmp_path)
    assert (tmp_path / "fig_absp_comparison.pdf").stat().st_size > 0 and (tmp_path / "fig_absp_comparison.png").stat().st_size > 0
    rec = json.load(open(tmp_path / "fig_absp_comparison.json"))["rows"]
    assert sum(r["status"] == "post-hoc" for r in rec) == 2


def test_label_format():
    assert fa.fmt([0.01, -3.61, 3.54]) == "0.0 [\u22123.6, +3.5]"
