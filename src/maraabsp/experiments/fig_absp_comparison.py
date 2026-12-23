"""Forest plot for the report: MA-ABSP minus original ABSP, BM25 and dense retrieval + reranker on the two novel benchmarks.
python -m maraabsp.experiments.fig_absp_comparison  -> results/paper5/fig_absp_comparison.{pdf,png,json}

Every value is read from committed summaries or recomputed from committed rows; nothing is typed by hand. All six are paired accuracy
differences in points, pooled over the 2,000 / 4,000 / 8,000-word budgets (per-question mean over budgets), with 95% paired cluster
bootstrap intervals by novel:
  original ABSP      results/baseline_absp/summary.json ("market - absp", pooled)   POST-HOC baseline, outside the scorecard
  BM25               study 4 H12 / study 5 H14 (results/mabsp_study{4,5}/report/summary.json; registered tests)
  dense + reranker   DetectiveQA: study 5 H15 (registered). InfiniteBench: no registered test; the study 4 market rows against the
                     hybrid check's dense + reranker rows (results/confirm_hybrid/main.jsonl), with the hybrid check's bootstrap and seed
                     (descriptive).
"""
import json
import pathlib

import numpy as np

from .confirm_hybrid import SEED as CH_SEED, boot
from .mabsp_study4 import BUDGETS4

R = pathlib.Path("results")
OUT = R / "paper5"
NAME = "fig_absp_comparison"
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
# comparator -> (label, colour, marker, filled). Original ABSP is highlighted (vermilion, diamond); the others are blue / dark grey.
STYLE = {"absp": ("Original ABSP (post-hoc)", "#d55e00", "D", True),
         "bm25": ("BM25", "#0072b2", "s", True),
         "dense_rerank": ("Dense + reranker", "#333333", "o", False)}
ORDER = ("absp", "bm25", "dense_rerank")


def _pts(d):
    return [100 * d["est"], 100 * d["lo"], 100 * d["hi"]]


def inf_market_minus_rerank(root=R):
    """Study 4 market (stored rows) minus the hybrid check's dense + reranker, pooled over budgets; hybrid-check bootstrap and seed."""
    X = {r["id"]: r for r in map(json.loads, open(root / "confirm_hybrid/main.jsonl"))}
    F = {r["id"]: r for r in map(json.loads, open(root / "mabsp_study4/main.jsonl"))}
    ids = [i for i in X if i in F]
    acc = lambda src, m: [np.mean([src[i]["methods"][f"{m}@{b}"]["pred"] == X[i]["y"] for b in BUDGETS4]) for i in ids]
    e, lo, hi, _p = boot(acc(F, "market"), acc(X, "dense_rerank"), [X[i]["cluster"] for i in ids], seed=CH_SEED)
    return [100 * e, 100 * lo, 100 * hi], len(ids)


def comparisons(root=R):
    """[(panel, n, comparator, [est, lo, hi] in points, source, status)] for the two panels."""
    A = json.load(open(root / "baseline_absp/summary.json"))
    S4 = json.load(open(root / "mabsp_study4/report/summary.json"))
    S5 = json.load(open(root / "mabsp_study5/report/summary.json"))
    rr, n_rr = inf_market_minus_rerank(root)
    n4, n5 = A["infbench"]["n"], A["detectiveqa"]["n"]
    assert n_rr == n4 == S4["questions"] and n5 == S5["a"]["questions"], "question counts differ between sources"
    ab = "results/baseline_absp/summary.json"
    return [
        ("InfiniteBench", n4, "absp", A["infbench"]["diff"]["market - absp"]["pooled"], ab, "post-hoc"),
        ("InfiniteBench", n4, "bm25", _pts(S4["tests"]["H12"]), "results/mabsp_study4/report/summary.json (H12)", "registered"),
        ("InfiniteBench", n4, "dense_rerank", rr, "results/mabsp_study4/main.jsonl + results/confirm_hybrid/main.jsonl", "descriptive"),
        ("DetectiveQA", n5, "absp", A["detectiveqa"]["diff"]["market - absp"]["pooled"], ab, "post-hoc"),
        ("DetectiveQA", n5, "bm25", _pts(S5["a"]["tests"]["H14"]), "results/mabsp_study5/report/summary.json (H14)", "registered"),
        ("DetectiveQA", n5, "dense_rerank", _pts(S5["a"]["tests"]["H15"]), "results/mabsp_study5/report/summary.json (H15)", "registered"),
    ]


def fmt(v):
    r = lambda x: 0.0 if abs(x) < 0.05 else x          # avoid "-0.0"
    return f"{r(v[0]):+.1f} [{r(v[1]):+.1f}, {r(v[2]):+.1f}]".replace("+0.0 ", "0.0 ").replace("-", "\u2212")


def plot(C, out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
                         "svg.fonttype": "none"})
    panels = list(dict.fromkeys(c[0] for c in C))
    fig, axes = plt.subplots(len(panels), 1, figsize=(5.4, 2.9), sharex=True, gridspec_kw={"hspace": 0.42})
    lo_all, hi_all = min(c[3][1] for c in C), max(c[3][2] for c in C)
    for k, (ax, panel) in enumerate(zip(axes, panels)):
        rows = sorted([c for c in C if c[0] == panel], key=lambda c: ORDER.index(c[2]))
        n = rows[0][1]
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(axis="x", colors=INK2, labelsize=7.5, length=2.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for i, (_p, _n, m, v, _s, _st) in enumerate(rows):
            y = len(rows) - 1 - i
            lab, col, mk, filled = STYLE[m]
            if m == "absp":
                ax.axhspan(y - 0.42, y + 0.42, color="#f6e7dd", lw=0, zorder=0)
            ax.plot([v[1], v[2]], [y, y], color=col, lw=1.4, solid_capstyle="butt", zorder=2)
            for x in (v[1], v[2]):
                ax.plot([x, x], [y - 0.13, y + 0.13], color=col, lw=1.0, zorder=2)
            ax.plot(v[0], y, marker=mk, ms=5.2 if mk != "D" else 4.8, color=col, markerfacecolor=col if filled else "white",
                    markeredgecolor=col, markeredgewidth=1.2, zorder=3)
            ax.annotate(fmt(v), (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7.5, color=INK)
        ax.set_yticks(range(len(rows)), [STYLE[c[2]][0] for c in rows][::-1], fontsize=8, color=INK)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(f"({'ab'[k]}) {panel} (n = {n})", loc="left", fontsize=8, color=INK, pad=3, fontweight="bold")
    axes[-1].set_xlim(np.floor(min(lo_all, -5) / 5) * 5, np.ceil(hi_all / 5) * 5)
    axes[-1].set_xlabel("Accuracy difference (percentage points)", fontsize=8, color=INK, labelpad=2)
    axes[0].annotate("Difference [95% CI]", (1.0, 1.0), xycoords="axes fraction", xytext=(4, 3),
                     textcoords="offset points", ha="left", va="bottom", fontsize=7, color=INK2)
    x0 = axes[-1].get_xlim()[0]
    axes[-1].annotate("\u2190 favours comparator", (0, 0), xycoords=("data", "axes fraction"), xytext=(-3, -27),
                      textcoords="offset points", ha="right", va="top", fontsize=7, color=INK2)
    axes[-1].annotate("favours MA-ABSP \u2192", (0, 0), xycoords=("data", "axes fraction"), xytext=(3, -27),
                      textcoords="offset points", ha="left", va="top", fontsize=7, color=INK2)
    del x0
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{NAME}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def main(root=R, out=OUT):
    C = comparisons(root)
    rec = [{"panel": p, "n": n, "comparator": m, "label": STYLE[m][0], "est": v[0], "lo": v[1], "hi": v[2], "source": s, "status": st}
           for p, n, m, v, s, st in C]
    meta = {"note": "MA-ABSP minus comparator, accuracy points pooled over 2,000/4,000/8,000 words; 95% paired cluster bootstrap by "
                    "novel. Original ABSP: post-hoc baseline, outside the registered scorecard. InfiniteBench dense + reranker: "
                    f"descriptive (study 4 market rows vs hybrid-check rows, bootstrap seed {CH_SEED}).", "rows": rec}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=1) + "\n")
    plot(C, out)
    for r in rec:
        print(f"{r['panel']:14s} {r['label']:26s} {fmt([r['est'], r['lo'], r['hi']])}   ({r['status']}; {r['source']})")


if __name__ == "__main__":
    main()
