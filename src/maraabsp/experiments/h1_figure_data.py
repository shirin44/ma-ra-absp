"""Build the H1 figure's CSV from a run's raw results.

python -m maraabsp.experiments.h1_figure_data --tag qwen7b_confirm --out docs/paper/figures/h1_retest.csv

Uses raw argmax and the published ABSP scoring (absp_normalized), like the registered verdict.
Panel "comp": e_comp over all n instances.
Panel "fix":  share of ABSP compression errors fixed. All three bars use the same errors: those where the
              constraint placebo and the oracle restore the same number (> 0) of spans, as in pilot_report.py.
95% CIs: percentile bootstrap. Each resample draws counterfactual pairs (or single instances) with
replacement from all instances, and is shared by every bar at every r. "fix" values are recalculated within
each resample, so the number of errors varies too. Resamples with no matched errors at that r are skipped.
OUT with "_differences" added to its name holds paired differences between bars. Both the CIs and the
differences are descriptive (exploratory) and do not affect the registered verdict.
Stops if a value differs from that run's summary.json, or if non-re-test data would be written into docs/."""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from ..decision.loss import CORRECT, loss_matrix
from ..metrics.errors import is_comp_error
from .pilot_report import analyse

B, SEED = 10000, 20261201
ORACLE, CONSTRAINT, NONGOLD = "Oracle (upper bound)", "Constraint placebo", "Non-gold placebo"
COMP = {"ABSP": "absp_normalized", "Random compression": "random"}
FIX = {ORACLE: "oracle_critical", CONSTRAINT: "placebo_constraint", NONGOLD: "placebo"}
DIFFS = [("comp", "ABSP", "Random compression"), ("fix", ORACLE, CONSTRAINT), ("fix", ORACLE, NONGOLD)]


def build(raw, meta, summary):
    analyse(raw, "argmax", meta["temperature"], loss_matrix(**meta["config"]["loss"]["default"]))
    by = defaultdict(dict)
    for r in raw:
        by[(r["compressor"], r["ratio"], r["variant"])][r["id"]] = r
    full = by[("full", 1.0, "full")]
    ids = list(full)
    names = sorted({full[i]["pair_id"] or i for i in ids})
    index = {c: k for k, c in enumerate(names)}
    cluster = np.array([index[full[i]["pair_id"] or i] for i in ids])
    ratios = sorted({k[1] for k in by if k[0] == "absp_normalized"})
    # (panel, r, condition) -> per-cluster numerator and denominator
    num, den, notes = {}, {}, []

    def add(key, ok, inc):
        num[key] = np.bincount(cluster, weights=np.array(ok, float) * np.array(inc, float), minlength=len(names))
        den[key] = np.bincount(cluster, weights=np.array(inc, float), minlength=len(names))

    for r in ratios:
        for cond, comp in COMP.items():
            rows = by[(comp, r, "compressed")]
            add(("comp", r, cond), [is_comp_error(rows[i]) for i in ids], [1] * len(ids))
        v = {c: by[("absp_normalized", r, var)] for c, var in FIX.items()}
        base = by[("absp_normalized", r, "compressed")]
        inc = [is_comp_error(base[i]) and len(v[CONSTRAINT][i]["restored"]) == len(v[ORACLE][i]["restored"]) > 0
               for i in ids]
        for cond, rows in v.items():
            add(("fix", r, cond), [rows[i]["d"] == CORRECT[rows[i]["y"]] for i in ids], inc)
        bad = sum(k and len(v[NONGOLD][i]["restored"]) != len(v[ORACLE][i]["restored"]) for i, k in zip(ids, inc))
        notes.append({"r": r, "ABSP errors": sum(is_comp_error(base[i]) for i in ids), "matched errors": sum(inc),
                      "matched errors where the non-gold placebo restored a different number of spans": bad})

    weights = np.random.default_rng(SEED).multinomial(len(names), np.full(len(names), 1 / len(names)), size=B)

    def boot(key):
        d = weights @ den[key]
        return np.divide(weights @ num[key], d, out=np.full(B, np.nan), where=d > 0)

    def ci(x):
        x = x[~np.isnan(x)]
        return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [np.nan, np.nan]

    boots, val, out = {k: boot(k) for k in num}, {}, []
    for (panel, r, cond) in num:
        k = (panel, r, cond)
        n = int(den[k].sum())
        val[k] = float(num[k].sum() / n) if n else np.nan
        lo, hi = ci(boots[k])
        out.append({"panel": panel, "r": r, "condition": cond, "value": val[k], "n": n, "ci_low": lo, "ci_high": hi})
    diffs = []
    for panel, a, b in DIFFS:
        for r in ratios:
            ka, kb = (panel, r, a), (panel, r, b)
            lo, hi = ci(boots[ka] - boots[kb])
            diffs.append({"panel": panel, "r": r, "difference": f"{a} minus {b}", "value": val[ka] - val[kb],
                          "n": int(den[ka].sum()), "ci_low": lo, "ci_high": hi, "status": "exploratory"})

    # Every value that also appears in the run's own report must match it.
    errs = {(e["method"], e["r"]): e for e in summary["argmax"]["errors"][1:]}
    rec = {(e["method"], e["r"]): e for e in summary["argmax"]["recovery"]}
    for r in ratios:
        rr = rec[("absp_normalized", r)]
        want = [(("comp", r, c), errs[(m, r)]["e_comp"]) for c, m in COMP.items()]
        want += [(("fix", r, CONSTRAINT), rr["constraint placebo: fixed (matched)"]),
                 (("fix", r, ORACLE), rr["oracle_critical: fixed (same errors)"])]
        assert int(den[("fix", r, ORACLE)].sum()) == rr["constraint placebo: matched errors"]
        for k, w in want:
            same = np.isnan(val[k]) if w is None else abs(val[k] - w) < 1e-9
            if not same:
                raise ValueError(f"{k}: {val[k]} does not match the report ({w})")
    return pd.DataFrame(out), pd.DataFrame(diffs), pd.DataFrame(notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, out = pathlib.Path("results/pilot") / args.tag, pathlib.Path(args.out)
    meta = json.load(open(run / "meta.json"))
    if meta.get("data") != "confirm" and pathlib.Path("docs").resolve() in out.resolve().parents:
        sys.exit("This run is not the re-test: it must not go into the paper's figure")
    raw = [json.loads(l) for l in open(run / "raw.jsonl")]
    bars, diffs, notes = build(raw, meta, json.load(open(run / "summary.json")))
    bars.to_csv(out, index=False)
    diffs.to_csv(out.with_name(out.stem + "_differences.csv"), index=False)
    print(notes.to_markdown(index=False), "\n")
    print(bars.round(3).to_markdown(index=False), "\n")
    print(diffs.round(3).to_markdown(index=False))


if __name__ == "__main__":
    main()
