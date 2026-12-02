"""python -m maraabsp.experiments.phase6b_report --tag TAG -> results/phase6b/TAG/report/ (from the raw test rows)

REPORT.md, summary.json and figures fig_h3b_{frontier,outcomes}. The H3b rules are in PHASE6B_PLAN.md, sections 5 and 6."""
import argparse
import json
import pathlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ..decision.loss import CORRECT, loss_matrix
from ..metrics.errors import summarize
from .phase5_report import Boot
from .phase6_report import diagnostics, fmt, rate
from .phase6b import ABSP, B6, DC, ESC, FULL, METHODS, ORACLE, P1

B_NOTE = ("View (a), all processed tokens, is primary. View (b) assumes that ABSP scores are already cached; it **was added after "
          "the H1 re-test token table had been seen**.")


def h3b(loss, unsafe, boot, X):
    """PHASE6B_PLAN.md section 5: all three conditions are required."""
    H = {"loss": {m: boot.diff(loss[DC], loss[m]) for m in (ABSP, P1, B6)},
         "unsafe": {m: boot.diff(unsafe[DC], unsafe[m]) for m in (ABSP, P1, B6)},
         "gap": boot.diff(loss[ABSP], loss[ORACLE])}
    H["c1"] = all(d["ci_high"] < 0 for d in H["loss"].values())
    H["c2"] = all(d["ci_high"] < 0 for d in H["unsafe"].values())
    H["gap_clear"] = H["gap"]["ci_low"] > 0
    H["fraction_closed"] = float((loss[ABSP] - loss[DC]).mean() / (loss[ABSP] - loss[ORACLE]).mean()) if H["gap_clear"] else None
    H["c3"] = bool(H["gap_clear"] and H["fraction_closed"] >= X)
    H["challengers_credited"] = H["loss"][P1]["ci_high"] < 0
    H["verdict"] = "SUPPORTED" if H["c1"] and H["c2"] and H["c3"] else "NOT SUPPORTED"
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug-data", help="debug only: a dev file and its first N cases, e.g. p5_dev:3")
    args = ap.parse_args()
    root = pathlib.Path("results/phase6b") / args.tag
    out = root / "report"
    out.mkdir(exist_ok=True)
    meta = json.load(open(root / "test_meta.json"))
    notes = json.load(open(root / "frozen" / "notes.json"))
    c, L = meta["config"]["phase6b"], loss_matrix(**meta["config"]["loss"]["default"])
    by = defaultdict(list)
    for r in map(json.loads, open(root / "test.jsonl")):
        by[r["method"]].append(r)
    name, n = (args.debug_data or "h3b_test:0").split(":")
    data = {x["id"]: x for x in list(map(json.loads, open(f"data/{name}.jsonl")))[:int(n) or None]}
    ids = list(data)
    assert set(by) == set(METHODS) and all([r["id"] for r in by[m]] == ids for m in METHODS), "every method must cover all planned cases, in order"
    boot = Boot([r["cluster"] for r in by[DC]], c["bootstrap"], c["seed"])
    loss = {m: np.array([L[r["y"]][r["d"]] for r in by[m]], float) for m in METHODS}
    unsafe = {m: np.array([r["d"] == "A" and r["y"] != "A" for r in by[m]], float) for m in METHODS}
    H = h3b(loss, unsafe, boot, c["gap_fraction"])
    zero = np.zeros(len(ids))
    outcomes, costs = [], []
    for m in METHODS:
        s, ci, u = summarize(by[m], L), boot.diff(loss[m], zero), boot.diff(unsafe[m], zero)
        outcomes.append({"method": m, "loss": ci["diff"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "accuracy": s["accuracy"],
                         "coverage": s["coverage"], "unsafe approval": u["diff"], "ua_low": u["ci_low"], "ua_high": u["ci_high"],
                         "IR": s["e_IR"], "UD": s["e_UD"], "UE": s["e_UE"]})
        k = {f: float(np.mean([r["cost"][f] for r in by[m]])) for f in by[m][0]["cost"]}
        costs.append({"method": m, "(a) total": float(np.mean([r["view_a"] for r in by[m]])), "(b) cache hit": float(np.mean([r["view_b"] for r in by[m]])),
                      "decision calls": k["calls"], "agent calls": k["agent_calls"], "agent tokens": k["agent_tokens"],
                      "latency s": sum(k[f] for f in k if f.endswith("latency"))})
    secondary = [{"comparison": f"DC - {m}", **boot.diff(loss[DC], loss[m])} for m in (FULL, ESC, ORACLE)]
    tok = [{"comparison": f"DC - {name}", "view": view, **boot.diff([r[key] for r in by[DC]], [r[key] for r in by[m]])}
           for name, m in (("full context", FULL), ("B6", B6), ("ABSP", ABSP), ("P1", P1)) for view, key in (("(a), primary", "view_a"), ("(b)", "view_b"))]
    by_len = [{"method": m, "length": t, "n": len(q := [i for i, r in enumerate(by[m]) if r["length"] == t]), "loss": float(loss[m][q].mean()),
               "unsafe approval": float(unsafe[m][q].mean()), "coverage": float(np.mean([by[m][i]["d"] != "H" for i in q]))}
              for m in (FULL, ABSP, P1, B6, DC, ORACLE) for t in ("short", "medium", "long") if any(r["length"] == t for r in by[m])]
    diag = diagnostics(by[DC], data)
    nnotes = sum(len(r["notes"]) for r in by[B6])
    b6 = {"note limit (chosen on dev)": notes["limit"], "dev rule met": notes["rule_met"], "workers per case": nnotes / len(ids),
          "notes cut off at the limit (test)": rate(sum(r["capped"] for r in by[B6]), nnotes)}
    # EXPLORATORY, added after the H3b results had been seen: where DC's difference from P1 comes from.
    p1 = {r["id"]: r for r in by[P1]}
    split = {}
    for r in by[DC]:
        assert r["d0"] == p1[r["id"]]["d"]
        if r["d"] != r["d0"]:
            k = "escalated after an objection" if r["disputed"] else "changed by the second decision"
            e = split.setdefault(k, {"cases": 0, "loss change per request": 0.0, "unsafe approvals removed": 0, "now correct": 0, "no longer correct": 0})
            e["cases"] += 1
            e["loss change per request"] += (L[r["y"]][r["d"]] - L[r["y"]][r["d0"]]) / len(ids)
            e["unsafe approvals removed"] += int(r["d0"] == "A" and r["y"] != "A") - int(r["d"] == "A" and r["y"] != "A")
            e["now correct"] += int(r["d"] == CORRECT[r["y"]])
            e["no longer correct"] += int(r["d0"] == CORRECT[r["y"]])
    posthoc = [{"how DC differs from P1": k, **v} for k, v in split.items()]
    below = [m for m in METHODS if m != ESC and loss[m].mean() >= loss[ESC].mean()]
    S = {"n": len(ids), "posthoc_dc_vs_p1": posthoc, "methods_not_below_escalate": below, "clusters": boot.m, "labels": dict(Counter(r["y"] for r in by[DC])), "meta": meta, "X": c["gap_fraction"],
         "note_check": {k: v for k, v in notes.items() if k != "meta"}, "H3b": H, "outcomes": outcomes, "costs": costs,
         "secondary_loss_differences": secondary, "token_differences": tok, "by_length": by_len, "challengers": diag, "b6": b6}
    json.dump(S, open(out / "summary.json", "w"), indent=1)

    def md(x):
        return pd.DataFrame(x).to_markdown(index=False, floatfmt=".3f")
    met = {True: "**met**", False: "**not met**"}
    gap = (f"{H['fraction_closed']:.1%} of the gap closed (point estimate; at least {c['gap_fraction']:.0%} needed)" if H["gap_clear"]
           else "no fraction is given, because the gap is not clearly above 0")
    statements = []
    if not H["challengers_credited"]:
        statements.append("There is **no clear evidence that the challengers help**: the interval for DC - P1 (same evidence, no challengers) is not "
                          "entirely below 0." + (" DC's advantage over ABSP and B6 could come from compression (P1)." if
                                                 all(H["loss"][m]["ci_high"] < 0 for m in (ABSP, B6)) else ""))
    else:
        statements.append("DC has a clearly lower loss than P1, so the challengers are credited with the difference.")
    esc = boot.diff(loss[DC], loss[ESC])
    if not esc["ci_high"] < 0:
        statements.append("DC **does not clearly beat always escalating**: the interval for the difference is not entirely below 0.")
    parts = [f"# H3b report: {H['verdict']}", "",
             f"Generated by `phase6b_report.py` from the raw results. {meta['model']} on {meta['device']}; git `{meta['git'][:7]}`; {len(ids)} cases in "
             f"{boot.m} clusters; argmax decisions; B6 note limit {notes['limit']} tokens. Intervals are 95% paired cluster bootstrap intervals "
             f"({c['bootstrap']:,} resamples).", "",
             f"## H3b: {H['verdict']} (all three conditions are required)", "",
             f"1. Lower loss than ABSP, P1 and B6: " + "; ".join(f"DC - {m} = {fmt(d)}" for m, d in H["loss"].items()) + f": {met[H['c1']]}",
             f"2. Fewer unsafe approvals than ABSP, P1 and B6: " + "; ".join(f"DC - {m} = {fmt(d)}" for m, d in H["unsafe"].items()) + f": {met[H['c2']]}",
             f"3. Closes at least {c['gap_fraction']:.0%} of the ABSP-to-oracle gap: gap = {fmt(H['gap'])}; {gap}: {met[H['c3']]}", "",
             "## Required statements (plan, sections 5 and 6)", "", f"- DC - always escalate: {fmt(esc)}"] + [f"- {t}" for t in statements] + [
             "- The oracle uses gold labels. It is a diagnostic upper bound, not a method. The gap fraction is a point estimate, not a measure of challenger quality.",
             "- Conjunctive clauses and the base rule are never shown to a challenger.",
             "- \"Not clearly better\" is not the same as \"equal\". No token claim is part of H3b.", "",
             f"- Under the default costs, **no method has a lower loss than always escalating ({loss[ESC].mean():.3f})**: "
             + ", ".join(f"{m} {loss[m].mean():.3f}" for m in below) + ".", "",
             "## Outcomes (argmax decisions)", "", md(outcomes), "", "## Other loss differences (descriptive)", "", md(secondary), "",
             "## Costs per request", "", B_NOTE + " Agent tokens include prompts and generated tokens. Latency adds measured call times.", "", md(costs), "",
             "## Token differences (descriptive)", "", md(tok), "", "## By policy length (descriptive)", "", md(by_len), "",
             "## Challenger diagnostics (gold labels are used only for this analysis)", "",
             md([{"measure": k, "value": v} for k, v in diag.items() if k != "counts"]), "", "Counts:", "", f"`{json.dumps(diag['counts'])}`", "",
             "## EXPLORATORY (post-hoc): where DC's difference from P1 comes from", "",
             "Added after the H3b results had been seen. DC's first proposal is P1's decision, so every difference comes from cases DC changed. "
             "Loss changes are DC minus P1, summed over these cases and divided by all requests.", "", md(posthoc), "",
             "## B6", "", md([{"measure": k, "value": v} for k, v in b6.items()]), "",
             "Truncation rates on dev (60 cases, 1,024-token check): " + ", ".join(f"{k}: {v:.1%}" for k, v in notes["truncation_rates"].items()), ""]
    (out / "REPORT.md").write_text("\n".join(parts))
    figures(S, loss, unsafe, boot, out)
    print("\n".join(parts[:16]))


STYLE = {FULL: ("black", "*"), ABSP: ("0.45", "s"), P1: ("#1b9e77", "P"), B6: ("#d95f02", "X"), DC: ("#08519c", "o"), ORACLE: ("0.25", "^")}


def figures(S, loss, unsafe, boot, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False})

    def save(fig, name):
        fig.savefig(out / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
        fig.savefig(out / f"{name}.png", dpi=300, metadata={"Software": None})
        plt.close(fig)
    zero = np.zeros(S["n"])
    cost = {c["method"]: c for c in S["costs"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, key, title in zip(axes, ("(a) total", "(b) cache hit"), ("(a) All tokens (primary)", "(b) ABSP scores cached")):
        for m, (col, mk) in STYLE.items():
            d = boot.diff(loss[m], zero)
            ax.errorbar(cost[m][key], d["diff"], yerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]], color=col, marker=mk, ms=6,
                        ls="none", elinewidth=0.7, capsize=2, label=m, mfc="white" if m == ORACLE else col)
        d = boot.diff(loss[ESC], zero)
        ax.axhspan(d["ci_low"], d["ci_high"], color="0.9", zorder=0)
        ax.axhline(d["diff"], color="black", lw=1, ls=(0, (1, 1)), label=f"{ESC} (0 tokens)")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Mean tokens per request")
        ax.set_xlim(0, None)
    axes[0].set_ylabel("Expected loss")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "fig_h3b_frontier")

    shown = [FULL, ABSP, P1, B6, DC, ORACLE]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, arr, lab, scale in ((axes[0], loss, "Expected loss", 1), (axes[1], unsafe, "Unsafe approvals (%)", 100)):
        for k, m in enumerate(shown):
            d = boot.diff(arr[m], zero)
            ax.bar(k, scale * d["diff"], color=STYLE[m][0], edgecolor="black", lw=0.5, hatch="//" if m == ORACLE else None,
                   alpha=0.5 if m == ORACLE else 1)
            ax.errorbar(k, scale * d["diff"], yerr=[[scale * (d["diff"] - d["ci_low"])], [scale * (d["ci_high"] - d["diff"])]],
                        color="black", elinewidth=0.7, capsize=2)
        ax.set_xticks(range(len(shown)), [m.split(" (")[0].replace("Decide-Challenge", "DC").replace("Chain of Agents", "B6") for m in shown],
                      rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(lab)
    axes[0].axhline(loss[ESC].mean(), color="black", lw=1, ls=(0, (1, 1)))
    fig.tight_layout()
    save(fig, "fig_h3b_outcomes")


if __name__ == "__main__":
    main()
