"""python -m maraabsp.experiments.phase5_report --tag TAG --split dev|test
Builds tables.md, summary.json and frontier plots in results/phase5/TAG/report_SPLIT/, from the raw rows only."""
import argparse
import json
import math
import pathlib
from collections import defaultdict

import numpy as np
import pandas as pd

from ..decision.loss import loss_matrix, risks
from ..decision.model import probs
from ..metrics.errors import summarize

AMORTIZED_NOTE = ("View (a), total tokens including DistilGPT2 on every request, is **primary** (Section 3). View (b) caches "
                  "ABSP scoring per policy and is a best case: the cost with a cache hit. **View (b) was added after the re-test token "
                  "table had been seen.** Sentence-encoder tokens are charged in (a) and (b). View (c) also caches span "
                  "embeddings; it is supplementary, was added by the assistant, and supports no claim. The benchmark "
                  "does not measure how many requests share a policy, so K is an assumption.")
P1, P2, REL = "P1 dependency-aware", "P2 learned acquisition", "P2 relevance acquisition"
ESC, FULL = "Always escalate", "B0 full context"


def matched_losses(rows, c, T, L):
    """Per-instance loss when exactly ceil(c*n) instances get their lower-risk autonomous action (plan, section 4.2)."""
    if rows[0]["logp"] is None:
        return None
    ranked = []
    for pos, r in enumerate(rows):
        k = risks(probs(r["logp"], T), L)
        d = min(("D", "A"), key=lambda a: k[a])
        ranked.append((k[d], pos, d))
    ranked.sort()
    take = {pos: d for _, pos, d in ranked[:math.ceil(c * len(rows) - 1e-9)]}
    return np.array([L[r["y"]][take.get(pos, "H")] for pos, r in enumerate(rows)], float)


class Boot:
    """Paired cluster bootstrap: the same resamples for every comparison."""

    def __init__(self, clusters, B, seed):
        names = sorted(set(clusters))
        idx = {c: i for i, c in enumerate(names)}
        self.c = np.array([idx[c] for c in clusters])
        self.m = len(names)
        self.w = np.random.default_rng(seed).multinomial(self.m, np.full(self.m, 1 / self.m), size=B)
        self.n = self.w @ np.bincount(self.c, minlength=self.m)

    def diff(self, a, b):
        """Mean(a) - mean(b), with its 95% interval."""
        x = np.asarray(a, float) - np.asarray(b, float)
        v = self.w @ np.bincount(self.c, weights=x, minlength=self.m) / self.n
        lo, hi = np.percentile(v, [2.5, 97.5])
        return {"diff": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def break_even(m, full):
    """Smallest whole K at which encoder + decision + proxy/K is below B0's tokens, else None."""
    gap = full - (m["encoder"] + m["decision"])
    if gap <= 0:
        return None
    return max(1, math.floor(m["proxy"] / gap) + 1)


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args()
    root = pathlib.Path("results/phase5") / args.tag
    out = root / f"report_{args.split}"
    out.mkdir(exist_ok=True)
    meta = json.load(open(root / f"eval_{args.split}_meta.json"))
    frozen = json.load(open(root / "frozen" / "summary.json"))
    raw = [json.loads(line) for line in open(root / f"eval_{args.split}.jsonl")]
    cfg, T = meta["config"], meta["temperature"]
    p5 = cfg["phase5"]
    by = defaultdict(list)
    for x in raw:
        by[(x["loss"], x["method"], x["r"])].append(x)
    ids = [x["id"] for x in by[("default", FULL, None)]]
    assert all([x["id"] for x in v] == ids for v in by.values()), "every method must cover the same instances in order"
    boot = Boot([x["cluster"] for x in by[("default", FULL, None)]], p5["bootstrap"], p5["seed"])
    summary, sections = {"n": len(ids), "meta": meta, "frozen": {k: v for k, v in frozen.items() if k != "rollouts_meta"}}, []

    def stats(loss, method, r):
        v, Lm = by[(loss, method, r)], loss_matrix(**cfg["loss"][loss])
        s = summarize(v, Lm)
        c = {k: float(np.mean([x["cost"][k] for x in v])) for k in v[0]["cost"]}
        tok = {"proxy": c["proxy_tokens"], "encoder": c["encoder_tokens"], "decision": c["decision_tokens"]}
        row = {"method": method, "r": r, "loss": s["loss"], "coverage": s["coverage"], "unsafe approval": s["e_UA"],
               "accuracy": s["accuracy"], "IR": s["e_IR"], "UD": s["e_UD"], "UE": s["e_UE"]}
        for cov in p5["coverages"]:
            ml = matched_losses(v, cov, T, Lm)
            row[f"loss@{cov}"] = None if ml is None else float(ml.mean())
        cost = {"method": method, "r": r, "(a) total": float(np.mean([x["view_a"] for x in v])),
                "(b) cache hit": float(np.mean([x["view_b"] for x in v])),
                **{f"(b) K={K}": tok["encoder"] + tok["decision"] + tok["proxy"] / K for K in p5["cache_K"]},
                "(c) suppl.": float(np.mean([x["view_c"] for x in v])), **tok, "calls": c["calls"],
                "steps": float(np.mean([x["steps"] for x in v])),
                "proxy s": c["proxy_latency"], "encoder s": c["encoder_latency"], "decision s": c["decision_latency"]}
        return row, cost

    for loss in cfg["loss"]:
        keys = sorted((k for k in by if k[0] == loss), key=lambda k: (k[2] is not None, k[2] or 0, k[1]))
        res = [stats(*k) for k in keys]
        summary[loss] = {"outcomes": [a for a, _ in res]}
        sections += [f"## Outcomes, loss matrix: {loss}" + (" (primary)" if loss == "default" else " (sensitivity)"), "",
                     "loss@c = loss at matched coverage c. Always escalate has no matched-coverage value.", "", table([a for a, _ in res]), ""]
        if loss == "default":
            full = next(c for _, c in res if c["method"] == FULL)["decision"]
            for _, c in res:
                skip = c["method"] in (FULL, ESC) or c["proxy"] == 0
                c["break-even K vs B0"] = "-" if skip else (break_even(c, full) or "none")
            summary["costs"] = [c for _, c in res]
            sections += ["## Per-request cost (mean tokens; latency in seconds when first computed)", "", AMORTIZED_NOTE, "",
                         table([c for _, c in res]), ""]

    # H2 and the token claims
    r, Ld, c0 = p5["primary_ratio"], loss_matrix(**cfg["loss"]["default"]), p5["coverages"][0]
    g = {m: by[("default", m, r)] for m in (P1, P2, REL)}
    native = {m: [Ld[x["y"]][x["d"]] for x in v] for m, v in {**g, ESC: by[("default", ESC, None)]}.items()}
    mc = {m: matched_losses(v, c0, T, Ld) for m, v in g.items()}
    acquired = int(sum(x["steps"] for x in g[P2]))
    checks = [{"check": "1. native loss: P2 - always escalate", **boot.diff(native[P2], native[ESC])},
              {"check": f"2. loss@{c0}: P2 - P1", **boot.diff(mc[P2], mc[P1])},
              {"check": f"3. loss@{c0}: P2 - relevance acquisition", **boot.diff(mc[P2], mc[REL])}]
    for k in checks:
        k["met"] = k["ci_high"] < 0
    verdict = "SUPPORTED" if acquired > 0 and all(k["met"] for k in checks) else "NOT SUPPORTED"
    f0 = by[("default", FULL, None)]
    tokens = []
    for view, name in (("view_a", "(a) total, primary"), ("view_b", "(b) cache hit, added after the re-test token table was seen")):
        d = boot.diff([x[view] for x in g[P2]], [x[view] for x in f0])
        tokens.append({"view": name, "P2 - B0 tokens": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                       "P2 uses fewer": d["ci_high"] < 0})
    summary["H2"] = {"verdict": verdict, "checks": checks, "acquisitions": acquired}
    summary["token_claims"] = tokens
    over = []
    for rr in p5["ratios"]:
        v = by[("default", P1, rr)]
        o = [x["budget_used"] / x["B0"] for x in v if x["overrun"]]
        over.append({"r": rr, "overrun rate": len(o) / len(v), "mean budget / B0 when overrun": float(np.mean(o)) if o else None,
                     "P2 cases where the diagnostic verification check failed (not used)": sum(not x["verified"] for x in by[("default", P2, rr)]),
                     "P2 acquisitions per request": float(np.mean([x["steps"] for x in by[("default", P2, rr)]]))})
    summary["overruns"] = over
    evidence = args.split == "test"
    head = [f"# Phase 5 report: {args.tag}, p5_{args.split} (generated by phase5_report.py)", ""]
    if not evidence:
        head += ["> **DEVELOPMENT RUN, NOT EVIDENCE.** The verdict line below only checks that the code works.", ""]
    if meta["limit"]:
        head += [f"> **Only the first {meta['limit']} instances were used (debugging).**", ""]
    head += [f"{meta['model']} on {meta['device']}; git `{meta['git']}`; n = {len(ids)} ({boot.m} clusters); temperature {T:.3f}. "
             f"Utility model: {frozen['selected']}; dev MSE {frozen['dev_mse']}, always predicting 0: {frozen['dev_mse_predict_zero']:.4f}.", "",
             f"**H2 (decision quality), r = {r}: {verdict}**{'' if evidence else ' (development only)'}. "
             f"P2 made {acquired} acquisitions at this r.", "", table(checks), "",
             "## Token claims (separate from H2)", "", AMORTIZED_NOTE, "", table(tokens), "",
             "## Budget overruns, verification and acquisitions (default loss)", "", table(over), ""]
    (out / "tables.md").write_text("\n".join(head + sections))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    plot(summary, out, p5, evidence)
    print("\n".join(head))


def plot(summary, out, p5, evidence):
    """Safety-cost frontiers: loss and unsafe approvals against (a) and (b) tokens, with coverage at each point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cost = {(c["method"], c["r"]): c for c in summary["costs"]}
    res = {(o["method"], o["r"]): o for o in summary["default"]["outcomes"]}
    style = {"B1 random": ("#bdbdbd", "v"), "B2 ABSP": ("#4a4a4a", "s"), "B4 ABSP + keywords": ("#8e6bbf", "D"),
             "B5 ABSP + relevance recovery": ("#f47230", "^"), P1: ("#00b894", "P"), P2: ("#257de0", "o")}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex="col", sharey="row")
    for j, (key, name) in enumerate((("(a) total", "(a) Total tokens per request (primary)"),
                                     ("(b) cache hit", "(b) Scoring cached per policy (best case)"))):
        for i, metric in enumerate(("loss", "unsafe approval")):
            ax = axes[i, j]
            for m, (col, mk) in style.items():
                pts = [(cost[(m, r)][key], res[(m, r)][metric], res[(m, r)]["coverage"]) for r in p5["ratios"]]
                ax.plot(*zip(*[p[:2] for p in pts]), color=col, marker=mk, lw=1, ms=5, label=m)
                for x, y, c in pts:
                    ax.annotate(f"{c:.0%}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=6, color=col)
            f = res[(FULL, None)]
            ax.scatter(cost[(FULL, None)][key], f[metric], color="black", marker="*", s=90, label=FULL, zorder=3)
            ax.annotate(f"{f['coverage']:.0%}", (cost[(FULL, None)][key], f[metric]), textcoords="offset points",
                        xytext=(5, 4), fontsize=6)
            ax.axhline(res[(ESC, None)][metric], color="#c0392b", ls="--", lw=1, label=f"{ESC} (0 tokens, 0% coverage)")
            ax.grid(color="#e6e6e6", lw=0.6)
            ax.set_ylabel("Expected loss" if metric == "loss" else "Unsafe approval rate")
            if i == 0:
                ax.set_title(name, fontsize=9, loc="left")
            else:
                ax.set_xlabel("Mean tokens per request")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", frameon=False, fontsize=7)
    note = "Labels show coverage. View (b) was added after the re-test token table had been seen."
    fig.suptitle(note if evidence else "DEVELOPMENT RUN, NOT EVIDENCE. " + note, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"frontier.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
