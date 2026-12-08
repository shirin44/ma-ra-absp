"""Post-hoc, descriptive (not pre-registered): python -m maraabsp.experiments.posthoc_compression -> results/posthoc/

1. The sentence market's gain over BM25 sentences (same relevance score) against the compression factor (document words / budget
   words), across studies 2, 3 and 4, with 95% cluster-bootstrap intervals, and the slope per doubling of the factor.
   Studies 2 and 3 use the 7B decider on QuALITY; study 4 the 14B decider on novels: the points are not a controlled comparison.
2. Study 4: pooled accuracy against the compute proxy (billions of parameters x tokens read), from its summary and raw rows."""
import json
import pathlib

import numpy as np

from .mabsp_report import Boot, load

OUT = pathlib.Path("results/posthoc")
SEED = 20261211
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"s2": "#257de0", "s3": "#f47230", "s4": "#00b894"}          # categorical slots 1-3 of the reference palette


def pairs():
    """(study, cluster, factor, market correct - bm25 correct) for every (question, budget)."""
    out = []
    for r in load(pathlib.Path("results/mabsp_study2/quality.jsonl")):
        for b in (0.1, 0.2, 0.3):
            m = r["methods"]
            out.append(("s2", r["cluster"], r["words"] / max(1, int(b * r["words"])),
                        float(m[f"market_sent_bm25@{b}"]["pred"] == r["y"]) - float(m[f"bm25@{b}"]["pred"] == r["y"])))
    for r in load(pathlib.Path("results/mabsp_study3/quality_test.jsonl")):
        for b in (0.1, 0.2, 0.3):
            m = r["methods"]
            out.append(("s3", r["cluster"], r["words"] / max(1, int(b * r["words"])),
                        float(m[f"one_round@{b}"]["pred"] == r["y"]) - float(m[f"bm25@{b}"]["pred"] == r["y"])))
    for r in load(pathlib.Path("results/mabsp_study4/main.jsonl")):
        for B in (2000, 4000, 8000):
            m = r["methods"]
            out.append(("s4", "s4" + r["cluster"], r["words"] / B, float(m[f"market@{B}"]["pred"] == r["y"]) - float(m[f"bm25@{B}"]["pred"] == r["y"])))
    return out


def points(P):
    """Studies 2 and 3: one point per budget. Study 4: six bins of equal size by factor."""
    pts = []
    for s in ("s2", "s3"):
        for lo, hi in ((9, 11), (4.5, 5.5), (3.2, 3.5)):
            sub = [p for p in P if p[0] == s and lo <= p[2] <= hi]
            pts.append((s, sub))
    s4 = sorted((p for p in P if p[0] == "s4"), key=lambda p: p[2])
    for k in np.array_split(np.arange(len(s4)), 6):
        pts.append(("s4", [s4[i] for i in k]))
    res = []
    for s, sub in pts:
        b = Boot([p[1] for p in sub], seed=SEED)
        d = b.mean(np.array([p[3] for p in sub]))
        res.append({"study": s, "n": len(sub), "clusters": b.m, "factor_median": float(np.median([p[2] for p in sub])), **d})
    return res


def slope(P):
    """Least-squares slope of the per-pair difference on log2(factor), with a cluster bootstrap interval (points per doubling)."""
    cl = sorted({p[1] for p in P})
    idx = {c: i for i, c in enumerate(cl)}
    x, y, c = np.log2([p[2] for p in P]), np.array([p[3] for p in P]), np.array([idx[p[1]] for p in P])
    fit = lambda w: np.polyfit(x, y, 1, w=np.sqrt(w))[0]
    est = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(SEED)
    bs = [fit(np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[c].astype(float) + 1e-12) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "pairs": len(P), "clusters": len(cl)}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_gain(res, sl):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    style(ax)
    ax.axhline(0, color=INK2, linewidth=0.8)
    names = {"s2": "Study 2 (QuALITY, 7B decider)", "s3": "Study 3 (QuALITY, 7B decider)", "s4": "Study 4 (novels, 14B decider)"}
    for s in ("s2", "s3", "s4"):
        q = [r for r in res if r["study"] == s]
        x = [r["factor_median"] * {"s2": 0.95, "s3": 1.05, "s4": 1.0}[s] for r in q]      # small offset so the points do not overlap
        y = [100 * r["est"] for r in q]
        e = [[100 * (r["est"] - r["lo"]) for r in q], [100 * (r["hi"] - r["est"]) for r in q]]
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=C[s], ecolor=C[s], elinewidth=1.2, capsize=0, label=names[s],
                    markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("Compression factor (document words / budget words, log scale)", color=INK, fontsize=9)
    ax.set_ylabel("Market minus BM25 (accuracy points)", color=INK, fontsize=9)
    ax.set_title(f"Market minus BM25 by compression factor\npooled slope {100 * sl['est']:+.1f} points per doubling "
                 f"[{100 * sl['lo']:+.1f}, {100 * sl['hi']:+.1f}]", color=INK, fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.01, "Post-hoc, descriptive. 95% cluster-bootstrap intervals. Studies differ in decider and data; no within-study slope is reliable.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_gain_vs_compression.{ext}", dpi=200)


def pareto():
    s = json.load(open("results/mabsp_study4/report/summary.json"))
    acc, cost = s["accuracy"], s["cost"]
    bid3, dec = cost["bid_tokens_3b"], cost["decider_tokens"]
    coa = load(pathlib.Path("results/mabsp_study4/coa.jsonl"))
    coa_tok = np.mean([r["methods"]["chain_of_agents"]["agent_tokens"] for r in coa])
    coa_dec = np.mean([r["methods"]["chain_of_agents"]["decider_tokens"] for r in coa])
    pts = {"market (3B agents)": (3 * bid3 + 14 * dec["market"], acc["market"]),
           "market (0.5B agents)": (0.5 * bid3 + 14 * dec["market_05b"], acc["market_05b"]),
           "bids only": (3 * bid3 + 14 * dec["bids_only"], acc["bids_only"]),
           "dense retrieval": (0.11 * bid3 + 14 * dec["dense"], acc["dense"]),
           "BM25": (14 * dec["bm25"], acc["bm25"]),
           "truncation": (14 * dec["trunc_middle"], acc["trunc_middle"])}
    s4 = s.get("chain_of_agents") or {}
    return pts, {"coa_proxy": float(3 * coa_tok + 14 * coa_dec), "coa_questions": len(coa), "read_all_proxy": cost["proxy_decider_reads_all"],
                 "coa_acc": s4.get("chain_of_agents"), "market_on_coa_subset": s4.get("market")}


def fig_pareto(pts, extra):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    style(ax)
    for k, (x, a) in pts.items():
        main = k.startswith("market")
        ax.errorbar([x / 1e3], [100 * a["est"]], yerr=[[100 * (a["est"] - a["lo"])], [100 * (a["hi"] - a["est"])]], fmt="o", ms=6 if main else 5,
                    color="#257de0" if main else INK2, elinewidth=1, capsize=0, markeredgecolor="white", markeredgewidth=1.5)
        dy = {"bids only": 4, "market (3B agents)": -9, "dense retrieval": -11}.get(k, -3)
        ax.annotate(k, (x / 1e3, 100 * a["est"]), textcoords="offset points", xytext=(7, dy), fontsize=8, color=INK)
    if extra["coa_acc"]:
        ax.plot([extra["coa_proxy"] / 1e3], [100 * extra["coa_acc"]["est"]], "s", ms=5, color="#f47230", markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"Chain of Agents (3B workers; {extra['coa_questions']}-question subset)", (extra["coa_proxy"] / 1e3, 100 * extra["coa_acc"]["est"]),
                    textcoords="offset points", xytext=(-8, -3), fontsize=8, color=INK, ha="right")
    ax.axvline(extra["read_all_proxy"] / 1e3, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.annotate("14B reads the whole novel\n(compute only; not run)", (extra["read_all_proxy"] / 1e3, 40), textcoords="offset points",
                xytext=(-6, 0), fontsize=7.5, color=INK2, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("Compute per question (billions of parameters x thousand tokens read, log scale)", color=INK, fontsize=9)
    ax.set_ylabel("Accuracy (%), pooled over budgets", color=INK, fontsize=9)
    ax.set_title("Study 4: accuracy against compute", color=INK, fontsize=9, loc="left")
    fig.text(0.01, 0.01, "Post-hoc, descriptive. Dense retriever counted as 0.11B reading the novel once. 95% cluster-bootstrap intervals.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_s4_accuracy_compute.{ext}", dpi=200)


def main():
    import matplotlib
    matplotlib.use("Agg")
    OUT.mkdir(parents=True, exist_ok=True)
    P = pairs()
    res, sl = points(P), slope(P)
    by = {s: slope([p for p in P if p[0] == s]) for s in ("s2", "s3", "s4")}
    pts, extra = pareto()
    fig_gain(res, sl)
    fig_pareto(pts, extra)
    S = {"note": "post-hoc, descriptive; not pre-registered", "gain_points": res, "slope_per_doubling": sl, "slope_by_study": by,
         "pareto": {k: {"proxy": x, "accuracy": a} for k, (x, a) in pts.items()}, "pareto_extra": extra}
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps({"slope": sl, "by_study": by}, indent=1))


if __name__ == "__main__":
    main()
