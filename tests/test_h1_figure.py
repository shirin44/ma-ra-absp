import json
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

from maraabsp.experiments.h1_figure_data import DIFFS, build

RUN = pathlib.Path("results/pilot/qwen7b")
SCRIPT = "docs/paper/figures/make_h1_figure.py"


@pytest.fixture(scope="module")
def built():
    raw = [json.loads(l) for l in open(RUN / "raw.jsonl")]
    return build(raw, json.load(open(RUN / "meta.json")), json.load(open(RUN / "summary.json")))


def test_every_group_has_one_denominator_and_valid_intervals(built):
    bars, diffs, _ = built
    assert len(bars) == 3 * 5 and len(diffs) == 3 * len(DIFFS)
    for _, g in bars.groupby(["panel", "r"]):
        assert g["n"].nunique() == 1
    assert ((bars.ci_low <= bars.value) & (bars.value <= bars.ci_high)).all()
    assert bars[["value", "ci_low", "ci_high"]].stack().between(0, 1).all()


def test_a_value_that_disagrees_with_the_report_is_rejected():
    raw = [json.loads(l) for l in open(RUN / "raw.jsonl")]
    s = json.load(open(RUN / "summary.json"))
    s["argmax"]["errors"][4]["e_comp"] += 0.02
    for e in s["argmax"]["errors"][1:]:
        e["e_comp"] += 0.02
    with pytest.raises(ValueError, match="does not match"):
        build(raw, json.load(open(RUN / "meta.json")), s)


def test_pilot_data_cannot_go_into_the_paper_folder():
    r = subprocess.run([sys.executable, "-m", "maraabsp.experiments.h1_figure_data", "--tag", "qwen7b",
                        "--out", "docs/paper/figures/should_not_exist.csv"], capture_output=True, text=True)
    assert r.returncode != 0 and "not the re-test" in r.stderr
    assert not pathlib.Path("docs/paper/figures/should_not_exist.csv").exists()


def test_figure_script_rejects_mixed_denominators(built, tmp_path):
    bars = built[0]
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    bars.to_csv(good, index=False)
    mixed: pd.DataFrame = bars.copy()
    mixed.loc[(mixed.panel == "fix") & (mixed.condition == "Non-gold placebo"), "n"] += 1
    mixed.to_csv(bad, index=False)

    def run(csv):
        return subprocess.run([sys.executable, SCRIPT, str(csv), str(tmp_path / "fig")], capture_output=True, text=True)
    assert run(good).returncode == 0 and (tmp_path / "fig.pdf").exists()
    r = run(bad)
    assert r.returncode != 0 and "denominators" in r.stderr
