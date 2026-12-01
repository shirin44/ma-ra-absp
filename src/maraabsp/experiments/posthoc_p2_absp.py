"""EXPLORATORY, post-hoc (PHASE6_PLAN.md, section 7): P2 vs ABSP on the finished H2 test results.
python -m maraabsp.experiments.posthoc_p2_absp -> results/phase5/qwen7b_p5/posthoc_p2_vs_absp.{json,md}"""
import json
import pathlib
from collections import defaultdict

import pandas as pd

from ..decision.loss import loss_matrix
from .phase5_report import P2, Boot, matched_losses

ROOT = pathlib.Path("results/phase5/qwen7b_p5")
ABSP = "B2 ABSP"


def main():
    meta = json.load(open(ROOT / "eval_test_meta.json"))
    p5, T, L = meta["config"]["phase5"], meta["temperature"], loss_matrix(**meta["config"]["loss"]["default"])
    by = defaultdict(list)
    for r in map(json.loads, open(ROOT / "eval_test.jsonl")):
        if r["loss"] == "default" and r["method"] in (P2, ABSP):
            by[(r["method"], r["r"])].append(r)
    out = []
    for r in p5["ratios"]:
        a, b = by[(P2, r)], by[(ABSP, r)]
        assert [x["id"] for x in a] == [x["id"] for x in b]
        boot = Boot([x["cluster"] for x in a], p5["bootstrap"], p5["seed"])
        for name, f in (("native loss", lambda v: [L[x["y"]][x["d"]] for x in v]),
                        ("loss at 50% coverage", lambda v: matched_losses(v, 0.5, T, L))):
            la, lb = list(f(a)), list(f(b))
            out.append({"r": r, "measure": name, "P2": sum(la) / len(la), "ABSP": sum(lb) / len(lb), **boot.diff(la, lb),
                        "P2 coverage": sum(x["d"] != "H" for x in a) / len(a), "ABSP coverage": sum(x["d"] != "H" for x in b) / len(b)})
    json.dump({"status": "exploratory, post-hoc", "n": len(a), "results": out}, open(ROOT / "posthoc_p2_vs_absp.json", "w"), indent=1)
    md = ("# EXPLORATORY, post-hoc: P2 vs ABSP on the finished H2 test results\n\n"
          "Requested after the H2 results had been seen, including that P2's loss was lower. It has no pass/fail criterion, is not corrected for "
          "multiple comparisons, and does not change the H2 verdict. Both methods start from different evidence, so this is not evidence "
          "that learned acquisition helps: P1, which makes no acquisitions, also differs from ABSP. Negative differences favour P2. Intervals are "
          f"95% paired cluster bootstrap intervals ({p5['bootstrap']:,} resamples, {len(a)} cases). Coverage is for the native decisions.\n\n"
          + pd.DataFrame(out).rename(columns={"diff": "P2 - ABSP"}).to_markdown(index=False, floatfmt=".3f") + "\n")
    (ROOT / "posthoc_p2_vs_absp.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
