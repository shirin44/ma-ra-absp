"""python -m maraabsp.experiments.phase6_report --tag TAG -> results/phase6/TAG/report/ (from the raw test rows)

REPORT.md, summary.json and the figures fig_phase6_{frontier,coverage,challengers}. The H3 rules and the required
statements are those in PHASE6_PLAN.md, sections 4 and 5."""
import argparse
import json
import math
import pathlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ..decision.loss import CORRECT, decide_argmax, loss_matrix, risks
from ..decision.model import probs
from ..metrics.errors import summarize
from .phase5_report import Boot
from .phase6 import ABSP, B6, DC, ESC, FULL, ORACLE, ORACLE_E0, P1, P2

ORDER = [ESC, FULL, ABSP, P1, P2, B6, DC, ORACLE, ORACLE_E0]
B_NOTE = ("View (a), all processed tokens, is primary. View (b) assumes that ABSP scores are already cached; it **was added after "
          "the H1 re-test token table had been seen**.")


def matched(rows, c, L):
    """Loss at matched coverage c: lowest min(R(A), R(D)) first and disputed cases last; ties in file order."""
    if rows[0]["logp"] is None:
        return None
    rank = []
    for pos, r in enumerate(rows):
        k = risks(probs(r["logp"], r["temperature"]), L)
        d = min(("D", "A"), key=lambda a: k[a])
        rank.append((r["disputed"], k[d], pos, d))
    rank.sort()
    take = {pos: d for _, _, pos, d in rank[:math.ceil(c * len(rows) - 1e-9)]}
    return np.array([L[r["y"]][take.get(pos, "H")] for pos, r in enumerate(rows)], float)


def h3(loss, boot, X):
    """loss: method -> per-case loss array. Returns the three conditions and the verdict."""
    out = {"dc_minus_absp": boot.diff(loss[DC], loss[ABSP]), "dc_minus_b6": boot.diff(loss[DC], loss[B6]),
           "gap": boot.diff(loss[ABSP], loss[ORACLE])}
    out["c1"] = out["dc_minus_absp"]["ci_high"] < 0
    out["c2"] = out["dc_minus_b6"]["ci_high"] < 0
    has_gap = out["gap"]["ci_low"] > 0
    out["gap_clear"] = has_gap
    out["fraction_closed"] = float((loss[ABSP] - loss[DC]).mean() / (loss[ABSP] - loss[ORACLE]).mean()) if has_gap else None
    out["c3"] = bool(has_gap and out["fraction_closed"] >= X)
    out["contrast"] = boot.diff(loss[ABSP] - loss[DC], X * (loss[ABSP] - loss[ORACLE]))
    out["verdict"] = "SUPPORTED" if out["c1"] and out["c2"] and out["c3"] else "NOT SUPPORTED"
    return out


def required_statements(loss, boot):
    """Section 5: attribution to the challengers (DC - P1), and escalation (DC - always escalate)."""
    p1, esc = boot.diff(loss[DC], loss[P1]), boot.diff(loss[DC], loss[ESC])
    s = []
    if not p1["ci_high"] < 0:
        s.append("There is **no clear evidence that the challengers help**: the interval for DC - P1 is not entirely below 0. "
                 "Any gain over ABSP could come from compression (P1).")
    if not esc["ci_high"] < 0:
        s.append("DC **does not clearly beat always escalating**: the interval for the difference is not entirely below 0.")
    return {"dc_minus_p1": p1, "dc_minus_escalate": esc}, s


def argmax_analysis(by, boot, L):
    """EXPLORATORY (PHASE6_PLAN.md, Note 1): the same rows, but with an argmax decision on the last log-probabilities."""
    act, out = {}, []
    for m in ORDER:
        act[m] = ["H" if r["logp"] is None or r["disputed"] else decide_argmax(probs(r["logp"])) for r in by[m]]
        rows = [{**r, "d": d} for r, d in zip(by[m], act[m], strict=True)]
        s = summarize(rows, L)
        out.append({"method": m, "loss": s["loss"], "accuracy": s["accuracy"], "coverage": s["coverage"], "unsafe approval": s["e_UA"]})
    loss = {m: np.array([L[r["y"]][d] for r, d in zip(by[m], act[m])], float) for m in ORDER}
    diffs = [{"comparison": n, **boot.diff(loss[a], loss[b])} for n, a, b in
             (("DC - P1", DC, P1), ("DC - ABSP", DC, ABSP), ("DC - B6", DC, B6), ("ABSP - oracle", ABSP, ORACLE))]
    return {"outcomes": out, "differences": diffs}


def low_coverage(outcomes, limit=0.05):
    """Note 1: True if every method except always escalate decides at most `limit` of cases automatically."""
    return all(o["coverage"] <= limit for o in outcomes if o["method"] != ESC)


def rate(a, b):
    return a / b if b else None


def diagnostics(rows, data):
    """Challenger diagnostics. Gold labels are used here, after the run, and never by the method."""
    c = Counter()
    for r in rows:
        gold = data[r["id"]]
        assert gold["label"] == r["y"]
        crit, gmin, E0 = set(gold["gold_critical"]), set(gold["gold_minimal"]), set(r["E0"])
        seen = {i for k in r["challengers"] for i in k["chunk"]}
        fl, lost = set(r["flagged"]), crit - E0
        c.update(cases=1, challengers=len(r["challengers"]), flagging=sum(bool(k["flags"]) for k in r["challengers"]),
                 case_flag=bool(fl), flags=len(fl), flags_crit=len(fl & crit), flags_min=len(fl & gmin),
                 lost=len(lost), lost_seen=len(lost & seen), lost_flagged=len(lost & fl), lost_restored=len(lost & set(r["E"])),
                 invalid=sum(k["invalid_ids"] for k in r["challengers"]), caps=sum(k["hit_cap"] for k in r["challengers"]),
                 unparsed=sum(not k["flags"] and "none" not in k["output"].lower() for k in r["challengers"]),
                 reviews=sum(k["review"] is not None for k in r["challengers"]),
                 objections=sum(k["review"] == "OBJECT" for k in r["challengers"]), disputed=r["disputed"], overrun=r["overrun"])
        want = CORRECT[r["y"]]
        if r["d"] != r["d0"]:
            c.update(changed=1, became_correct=r["d"] == want, became_wrong=r["d0"] == want,
                     stayed_wrong=want not in (r["d"], r["d0"]), changed_to_escalate=r["d"] == "H")
    g = lambda k: int(c[k])
    return {"counts": {k: int(v) for k, v in c.items()},
            "challengers per case": rate(g("challengers"), g("cases")),
            "flag rate, challengers": rate(g("flagging"), g("challengers")), "flag rate, cases": rate(g("case_flag"), g("cases")),
            "flag precision, gold-critical": rate(g("flags_crit"), g("flags")), "flag precision, gold minimal set": rate(g("flags_min"), g("flags")),
            "omitted critical spans shown to a challenger": rate(g("lost_seen"), g("lost")),
            "omitted critical spans flagged": rate(g("lost_flagged"), g("lost")),
            "omitted critical spans restored (with closure)": rate(g("lost_restored"), g("lost")),
            "objection rate in reviews": rate(g("objections"), g("reviews")), "dispute rate, cases": rate(g("disputed"), g("cases")),
            "budget overrun rate": rate(g("overrun"), g("cases"))}


def fmt(d):
    return f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = pathlib.Path("results/phase6") / args.tag
    out = root / "report"
    out.mkdir(exist_ok=True)
    meta = json.load(open(root / "test_meta.json"))
    frozen = json.load(open(root / "frozen" / "temperatures.json"))
    c6, L = meta["config"]["phase6"], loss_matrix(**meta["config"]["loss"]["default"])
    by = defaultdict(list)
    for r in map(json.loads, open(root / "test.jsonl")):
        by[r["method"]].append(r)
    data = {x["id"]: x for x in map(json.loads, open("data/p6_test.jsonl"))}
    ids = list(data)
    assert set(by) == set(ORDER) and all([r["id"] for r in by[m]] == ids for m in ORDER), "every method must cover all planned cases, in order"
    boot = Boot([r["cluster"] for r in by[DC]], c6["bootstrap"], c6["seed"])
    loss = {m: np.array([L[r["y"]][r["d"]] for r in by[m]], float) for m in ORDER}
    H = h3(loss, boot, c6["gap_fraction"])
    req, statements = required_statements(loss, boot)
    zero = np.zeros(len(ids))
    outcomes, costs = [], []
    for m in ORDER:
        v, s, ci = by[m], summarize(by[m], L), boot.diff(loss[m], zero)
        row = {"method": m, "loss": ci["diff"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "coverage": s["coverage"],
               "unsafe approval": s["e_UA"], "accuracy": s["accuracy"], "IR": s["e_IR"], "UD": s["e_UD"], "UE": s["e_UE"]}
        for c in (0.3, 0.5, 0.7):
            ml = matched(v, c, L)
            row[f"loss@{c}"] = None if ml is None else float(ml.mean())
        outcomes.append(row)
        k = {f: float(np.mean([r["cost"][f] for r in v])) for f in v[0]["cost"]}
        costs.append({"method": m, "(a) total": float(np.mean([r["view_a"] for r in v])), "(b) cache hit": float(np.mean([r["view_b"] for r in v])),
                      **{f"(b) K={K}": k["encoder_tokens"] + k["decision_tokens"] + k["agent_tokens"] + k["proxy_tokens"] / K for K in (10, 100)},
                      "proxy": k["proxy_tokens"], "encoder": k["encoder_tokens"], "decision": k["decision_tokens"], "agent": k["agent_tokens"],
                      "decision calls": k["calls"], "agent calls": k["agent_calls"],
                      "latency s": sum(k[f] for f in k if f.endswith("latency"))})
    tok = [{"comparison": f"DC - {name}", "view": view, **boot.diff([r[key] for r in by[DC]], [r[key] for r in by[m]])}
           for name, m in (("full context", FULL), ("B6", B6), ("ABSP", ABSP), ("P1", P1))
           for view, key in (("(a), primary", "view_a"), ("(b)", "view_b"))]
    secondary = [{"comparison": f"DC - {m}", **boot.diff(loss[DC], loss[m])} for m in (P1, P2, FULL, ESC, ORACLE)]
    by_len = [{"method": m, "target words": t, "n": len(q := [i for i, r in enumerate(by[m]) if r["length"] == t]),
               "loss": float(loss[m][q].mean()), "coverage": float(np.mean([by[m][i]["d"] != "H" for i in q])),
               "(a) total": float(np.mean([by[m][i]["view_a"] for i in q]))}
              for m in (FULL, ABSP, P1, B6, DC) for t in sorted({r["length"] for r in by[m]}, key=lambda s: int(s.split("_")[1]))]
    am, low = argmax_analysis(by, boot, L), low_coverage(outcomes)
    if low:
        statements.append("**Coverage is at most 5% for every method except always escalate.** The verdict reflects the cost-sensitive rule "
                          "giving almost no automatic decisions. It is **uninformative about whether challengers help** (plan, Note 1).")
    diag = diagnostics(by[DC], data)
    nnotes = sum(len(r["notes"]) for r in by[B6])
    diag_b6 = {"workers per case": nnotes / len(ids), "notes that reached the cap": rate(sum(r["capped"] for r in by[B6]), nnotes)}
    p2 = {"acquisitions per case": float(np.mean([r["steps"] for r in by[P2]])), "cases with an acquisition": float(np.mean([r["steps"] > 0 for r in by[P2]]))}
    S = {"n": len(ids), "clusters": boot.m, "labels": dict(Counter(r["y"] for r in by[DC])), "meta": meta, "X": c6["gap_fraction"],
         "temperatures": {k: frozen[k] for k in ("full", "b6", "n", "labels")}, "H3": H, "required": req, "statements": statements,
         "outcomes": outcomes, "costs": costs, "token_differences": tok, "secondary_loss_differences": secondary, "by_length": by_len,
         "challengers": diag, "b6": diag_b6, "p2": p2, "exploratory_argmax": am, "low_coverage": low}
    json.dump(S, open(out / "summary.json", "w"), indent=1)

    def md(x):
        return pd.DataFrame(x).to_markdown(index=False, floatfmt=".3f")
    met = {True: "**met**", False: "**not met**"}
    gap_text = (f"{H['fraction_closed']:.1%} of the gap closed (point estimate; at least {c6['gap_fraction']:.0%} needed)" if H["gap_clear"]
                else "no fraction is given, because the gap is not clearly above 0")
    parts = [f"# Phase 6 report: H3 {H['verdict']}", "",
             f"Generated by `phase6_report.py` from the raw results. {meta['model']} on {meta['device']}; git `{meta['git'][:7]}`; {len(ids)} cases in "
             f"{boot.m} clusters; temperature {meta['temperature']:.3f} (B6: {meta['temperature_b6']:.3f}). Intervals are 95% paired cluster bootstrap "
             f"intervals ({c6['bootstrap']:,} resamples).", "",
             f"## H3: {H['verdict']} (all three conditions are required)", "",
             f"1. Lower loss than ABSP: DC - ABSP = {fmt(H['dc_minus_absp'])}: {met[H['c1']]}",
             f"2. Lower loss than Chain of Agents: DC - B6 = {fmt(H['dc_minus_b6'])}: {met[H['c2']]}",
             f"3. Closes at least {c6['gap_fraction']:.0%} of the ABSP-to-oracle gap: gap = {fmt(H['gap'])}; {gap_text}: {met[H['c3']]}", "",
             f"Not used in condition 3: (ABSP - DC) - {c6['gap_fraction']} x gap = {fmt(H['contrast'])}.", "",
             "## Required statements (plan, section 5)", "",
             f"- DC - P1 (the same evidence without challengers): {fmt(req['dc_minus_p1'])}",
             f"- DC - always escalate: {fmt(req['dc_minus_escalate'])}"] + [f"- {t}" for t in statements] + [
             "- The oracles use gold labels. They are diagnostic upper bounds, not methods. The H3 oracle restores spans to ABSP, not to DC's E0.",
             "- No token claim is part of H3.", "",
             "## Outcomes", "", "loss@c is the loss at matched coverage c. Always escalate has no matched-coverage value.", "", md(outcomes), "",
             "## Secondary loss differences (descriptive)", "", md(secondary), "",
             "## Costs per request", "", B_NOTE + " Agent tokens include prompts and generated tokens. Latency adds measured call times and "
             "does not reflect running challengers in parallel.", "", md(costs), "",
             "## Token differences (descriptive)", "", md(tok), "", "## By policy length (descriptive)", "", md(by_len), "",
             "## Challenger diagnostics (gold labels are used only for this analysis)", "",
             md([{"measure": k, "value": v} for k, v in diag.items() if k != "counts"]), "", "Counts:", "", f"`{json.dumps(diag['counts'])}`", "",
             "## EXPLORATORY: argmax decisions (plan, Note 1)", "",
             "Added before the test but after seeing the calibration results. **It does not change the H3 verdict.** It applies argmax to each method's last "
             "log-probabilities; disputed DC cases still take H. DC's challengers still responded to the cost-sensitive proposal, so this is "
             "**not a test of an argmax version of Decide-Challenge**.", "", md(am["outcomes"]), "",
             md(am["differences"]), "", "## B6 and P2 diagnostics", "", md([{"measure": k, "value": v} for k, v in {**diag_b6, **p2}.items()]), ""]
    (out / "REPORT.md").write_text("\n".join(parts))
    figures(S, by, loss, boot, L, out)
    print("\n".join(parts[:22]))


STYLE = {ABSP: ("0.45", "s", "--"), P1: ("#1b9e77", "P", "-."), P2: ("0.6", "D", ":"), B6: ("#d95f02", "X", "--"), DC: ("#08519c", "o", "-"),
         FULL: ("black", "*", "-"), ORACLE: ("0.25", "^", (0, (5, 1)))}


def figures(S, by, loss, boot, L, out):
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
        for m, (col, mk, _) in STYLE.items():
            d = boot.diff(loss[m], zero)
            ax.errorbar(cost[m][key], d["diff"], yerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]], color=col, marker=mk,
                        ms=8 if m == FULL else 6, ls="none", elinewidth=0.7, capsize=2, label=m, mfc="white" if m == ORACLE else col)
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
    save(fig, "fig_phase6_frontier")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    grid = np.linspace(0.05, 1, 20)
    shown = [FULL, ABSP, P1, B6, DC, ORACLE]
    for k, m in enumerate(shown):
        col, mk, ls = STYLE[m]
        ax.plot(grid, [matched(by[m], c, L).mean() for c in grid], color=col, ls=ls, lw=1.2, label=m)
        for c in (0.3, 0.5, 0.7):
            d = boot.diff(matched(by[m], c, L), zero)
            ax.errorbar(c + (k - 2.5) * 0.008, d["diff"], yerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]], color=col,
                        marker=mk, ms=4.5, elinewidth=0.6, capsize=1.5, mfc="white" if m == ORACLE else col)
    ax.axhline(loss[ESC].mean(), color="black", lw=1, ls=(0, (1, 1)), label=ESC)
    ax.set_xlabel("Coverage $c$")
    ax.set_ylabel("Expected loss (the rest escalated)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, None)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    save(fig, "fig_phase6_coverage")

    names = ["flag rate, cases", "flag precision, gold-critical", "omitted critical spans shown to a challenger",
             "omitted critical spans flagged", "omitted critical spans restored (with closure)", "dispute rate, cases"]
    vals = [S["challengers"][k] for k in names]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y, [100 * (v or 0) for v in vals], color="0.55", edgecolor="black", lw=0.5, height=0.6)
    for yy, v in zip(y, vals):
        ax.text(100 * (v or 0) + 1.5, yy, "n/a" if v is None else f"{100 * v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, [n[0].upper() + n[1:] for n in names])
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Percent (computed with gold labels after the run)")
    fig.tight_layout()
    save(fig, "fig_phase6_challengers")


if __name__ == "__main__":
    main()
