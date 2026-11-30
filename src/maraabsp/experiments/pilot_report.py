"""python -m maraabsp.experiments.pilot_report --tag NAME -> tables.md and summary.json in results/pilot/NAME/.
Every number comes from that folder's raw.jsonl."""
import argparse
import json
import pathlib
import random
from collections import Counter, defaultdict

import pandas as pd

from ..decision.loss import CORRECT, decide, decide_argmax, loss_matrix
from ..decision.model import probs
from ..metrics.errors import is_comp_error, summarize

COMPRESSORS = ("absp_normalized", "absp_column_sum", "random")


def cluster_ci(rows, f, seed=0, B=2000):
    """95% bootstrap CI, resampling counterfactual pairs together."""
    cl = defaultdict(list)
    for r in rows:
        cl[r["pair_id"] or r["id"]].append(f(r))
    groups, rng, vals = list(cl.values()), random.Random(seed), []
    for _ in range(B):
        s = [v for g in rng.choices(groups, k=len(groups)) for v in g]
        vals.append(sum(s) / len(s))
    vals.sort()
    return f"[{vals[int(.025 * B)]:.2f}, {vals[int(.975 * B)]:.2f}]"


def table(rows):
    return pd.DataFrame(rows).round(3).to_markdown(index=False)


def analyse(raw, rule, T, L):
    for r in raw:
        p = probs(r["logp"], T)
        r["d"] = decide(p, L) if rule == "cost_sensitive" else decide_argmax(p)
    full = {r["id"]: r for r in raw if r["variant"] == "full"}
    for r in raw:
        r["d_full"] = full[r["id"]]["d"]
    by = defaultdict(dict)
    for r in raw:
        by[(r["compressor"], r["ratio"], r["variant"])][r["id"]] = r
    errs, rec = [], []
    b0 = list(full.values())
    keep = ("accuracy", "e_UA", "e_IR", "e_UD", "e_UE", "loss", "coverage", "escalation")
    s0 = summarize(b0, L)
    errs.append({"method": "B0 full", "r": 1.0, **{k: s0[k] for k in keep},
                 "tokens": sum(r["decision_tokens"] for r in b0) / len(b0), "proxy_tokens": 0.0, "r_w": 1.0, "r_tok": 1.0})
    for (c, ratio, v), d in sorted(by.items()):
        if c == "full" or v != "compressed":
            continue
        rows = list(d.values())
        s = summarize(rows, L)
        errs.append({"method": c, "r": ratio, **{k: s[k] for k in keep}, "e_comp": s["e_comp"],
                     "e_comp 95% CI": cluster_ci(rows, is_comp_error), "e_comp_UA": s["e_comp_UA"],
                     "flip_rate": s["flip_rate"], "tokens": sum(r["decision_tokens"] for r in rows) / len(rows),
                     "proxy_tokens": sum(r["proxy_tokens"] for r in rows) / len(rows),
                     "r_w": sum(r["r_w"] for r in rows) / len(rows), "r_tok": sum(r["r_tok"] for r in rows) / len(rows)})
        bad = [r["id"] for r in rows if is_comp_error(r)]
        flips = [r["id"] for r in rows if r["d"] != r["d_full"]]
        row = {"method": c, "r": ratio, "comp. errors": len(bad), "flips": len(flips)}
        for var in ("oracle_critical", "oracle_certify", "placebo"):
            o = by[(c, ratio, var)]
            row[f"{var}: errors fixed"] = sum(o[i]["d"] == CORRECT[o[i]["y"]] for i in bad) / len(bad) if bad else None
            row[f"{var}: flips undone"] = sum(o[i]["d"] == o[i]["d_full"] for i in flips) / len(flips) if flips else None
            row[f"{var}: accuracy"] = sum(q["d"] == CORRECT[q["y"]] for q in o.values()) / len(o)
            row[f"{var}: tokens"] = sum(q["decision_tokens"] for q in o.values()) / len(o)
        pc = by.get((c, ratio, "placebo_constraint"))
        if pc:
            oc = by[(c, ratio, "oracle_critical")]
            same = [i for i in bad if len(pc[i]["restored"]) == len(oc[i]["restored"]) > 0]

            def fixed(o, ids=same):
                return sum(o[i]["d"] == CORRECT[o[i]["y"]] for i in ids) / len(ids) if ids else None
            row["constraint placebo: matched errors"] = len(same)
            row["constraint placebo: fixed (matched)"] = fixed(pc)
            row["oracle_critical: fixed (same errors)"] = fixed(oc)
            row["placebo_constraint: accuracy"] = sum(q["d"] == CORRECT[q["y"]] for q in pc.values()) / len(pc)
        rec.append(row)
    return errs, rec


def omission(raw, tau):
    out = []
    for c in COMPRESSORS:
        for ratio in sorted({r["ratio"] for r in raw if r["compressor"] == c}):
            rows = [r for r in raw if (r["compressor"], r["ratio"], r["variant"]) == (c, ratio, "compressed")]
            om = oc = omin = cr = cr_om = cr_dam = have = any_om = pl_eq = 0
            for r in rows:
                o = {i for i, f in enumerate(r["kept_fraction"]) if f < tau}
                crit, gmin = set(r["gold_critical"]), set(r.get("gold_certifying", r["gold_minimal"]))   # older runs used the first name
                om, oc, omin = om + len(o), oc + len(o & crit), omin + len(o & gmin)
                cr, cr_om = cr + len(crit), cr_om + len(o & crit)
                cr_dam += sum(r["kept_fraction"][i] < 1 for i in crit)
                have, any_om = have + bool(crit), any_om + bool(o & crit)
            n_restored = {v: {r["id"]: len(r["restored"]) for r in raw
                              if (r["compressor"], r["ratio"], r["variant"]) == (c, ratio, v)}
                          for v in ("oracle_critical", "placebo")}
            pl_eq = sum(n_restored["oracle_critical"][i] == n for i, n in n_restored["placebo"].items())
            out.append({"method": c, "r": ratio, "omitted spans": om,
                        "share gold-critical": oc / om if om else None, "share in certifying set": omin / om if om else None,
                        "critical spans": cr, "critical omitted": cr_om / cr if cr else None,
                        "critical not intact": cr_dam / cr if cr else None,
                        "instances with a critical span": have, "of those, >=1 omitted": any_om / have if have else None,
                        "placebo size matched": f"{pl_eq}/{len(rows)}"})
    return out


def restored_words(raw, compressor, ratio):
    """Mean number of words in the restored spans (full span length)."""
    out = {}
    for v in ("oracle_critical", "placebo"):
        rs = [r for r in raw if (r["compressor"], r["ratio"], r["variant"]) == (compressor, ratio, v)]
        if any("span_words" not in r for r in rs):
            return None
        out[v] = sum(r["span_words"][i] for r in rs for i in r["restored"]) / len(rs)
    return out


def check_h1(h1, errs, rec, majority):
    checks = []
    for e, r in zip(errs[1:], rec, strict=True):
        assert (e["method"], e["r"]) == (r["method"], r["r"])
        if e["method"] != h1["compressor"]:
            continue
        fix, pl = r["oracle_critical: errors fixed"], r["placebo: errors fixed"]
        ok = bool(e["e_comp"] >= h1["min_e_comp"] and fix is not None
                  and fix >= h1["min_oracle_fix_rate"] and fix > pl)
        row = {"r": e["r"], "e_comp": e["e_comp"], "oracle fix (upper bound)": fix, "placebo fix": pl}
        if h1.get("oracle_must_beat_constraint_placebo"):
            cp, oc = r.get("constraint placebo: fixed (matched)"), r.get("oracle_critical: fixed (same errors)")
            row.update({"matched errors": r.get("constraint placebo: matched errors"),
                        "constraint placebo fix (matched)": cp, "oracle fix (same errors)": oc})
            ok = ok and cp is not None and oc > cp      # with no matched errors, this check is not met
        checks.append({**row, "all met": ok})
    b0 = errs[0]["accuracy"]
    testable = b0 > majority or not h1["b0_must_beat_majority"]
    verdict = ("UNTESTABLE" if not testable else
               "SUPPORTED" if any(c["all met"] for c in checks) else "NOT SUPPORTED")
    return {"verdict": verdict, "decision_rule": h1["decision_rule"], "b0_accuracy": b0,
            "majority_rate": majority, "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    out = pathlib.Path("results/pilot") / ap.parse_args().tag
    raw = [json.loads(l) for l in open(out / "raw.jsonl")]
    meta = json.load(open(out / "meta.json"))
    cfg, T = meta["config"], meta["temperature"]
    L, h1 = loss_matrix(**cfg["loss"]["default"]), cfg["h1_criteria"]
    criteria = {"current criteria": h1}
    if "h1_criteria_v1" in cfg:
        criteria["original criteria (v1)"] = cfg["h1_criteria_v1"]
    results = {}
    full = [r for r in raw if r["variant"] == "full"]
    n, labels = len(full), Counter(r["y"] for r in full)
    majority = max(labels.values()) / n
    md = ["## Run", "", f"- Started {meta['started']}, finished {meta['finished']}; git `{meta['git']}`; seed {cfg['seed']}",
          f"- {meta.get('model', cfg['decision']['dev_model'])} on {meta['device']}; proxy {cfg['compression']['proxy_model']}, T={cfg['compression']['window']}",
          f"- {n} instances, {len(raw)} decision rows; labels {dict(labels)}",
          f"- Label first-token ids {meta['label_first_tokens']}; mean probability on the three label tokens "
          f"(full context): {sum(r['mass'] for r in full) / n:.3f}",
          f"- Temperature {T:.3f}, fit on {meta['calibration_n']} calibration instances "
          f"(NLL {meta['calibration_nll_T1']:.3f} at T=1, {meta['calibration_nll_T']:.3f} fitted; uniform = 1.099)", ""]
    md += ["## Trivial baselines", "", table(
        [{"policy": f"always {d}", "accuracy": sum(CORRECT[r["y"]] == d for r in full) / n,
          "loss": sum(L[r["y"]][d] for r in full) / n} for d in "ADH"]), ""]
    summary = {"n": n, "majority_rate": majority}
    for rule in ("cost_sensitive", "argmax"):
        errs, rec = analyse(raw, rule, T, L)
        tag = " (PRIMARY, used for the H1 verdict)" if rule == h1["decision_rule"] else " (secondary)"
        conf = Counter((r["y"], r["d"]) for r in full)
        md += [f"## Decision rule: {rule}{tag}", "", "### Full-context (B0) decisions by true label", "",
               table([{"y": y, **{f"d={d}": conf[(y, d)] for d in "ADH"}} for y in "ADI"]), "",
               "### Errors and cost (mean tokens per instance)", "", table(errs), "",
               "### Recovery (oracle = diagnostic upper bound, not a method; n/a when there is nothing to fix)", "", table(rec), ""]
        summary[rule] = {"errors": errs, "recovery": rec}
        results[rule] = (errs, rec)
    verdicts = {name: check_h1(c, *results[c["decision_rule"]], majority) for name, c in criteria.items()}
    summary["h1"] = verdicts["current criteria"]
    summary["h1_all"] = verdicts
    top = ["# Pilot tables (generated by pilot_report.py)", "",
           "**Oracle results (oracle_critical, oracle_certify) are a DIAGNOSTIC UPPER BOUND, NOT A METHOD.** They use gold",
           "labels to choose which spans to restore, and no system has those labels at inference time.", "", "## Full-context model vs decision rule", "",
           "Raw argmax is the model's most likely label; it ignores the loss matrix and is unaffected by temperature.",
           "The cost-sensitive decision also applies temperature and the loss matrix.", "",
           table([{"decision": r, "B0 accuracy": results[r][0][0]["accuracy"], "majority rate": majority,
                   "beats majority": results[r][0][0]["accuracy"] > majority,
                   "escalation rate": results[r][0][0]["escalation"]} for r in ("argmax", "cost_sensitive")]), ""]
    for name, v in verdicts.items():
        top += [f"**H1 verdict, {name}, decision rule {v['decision_rule']}: {v['verdict']}**", "", table(v["checks"]), ""]
    sizes = [{"method": c, "r": ratio, **{f"{k}: words restored": v for k, v in w.items()}}
             for c in COMPRESSORS for ratio in sorted({r["ratio"] for r in raw if r["compressor"] == c})
             if (w := restored_words(raw, c, ratio))]
    md = top + md
    if sizes:
        md += ["## Placebo length matching (mean words per instance in the restored spans)", "", table(sizes), ""]
    md += [f"## What compression drops (omitted = under {cfg['compression']['omitted_threshold']:.0%} of words kept)", "",
           table(omission(raw, cfg["compression"]["omitted_threshold"])), ""]
    open(out / "tables.md", "w").write("\n".join(md))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
