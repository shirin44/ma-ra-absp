"""Figure: compression-induced errors and targeted recovery (H1).

Usage: python make_h1_figure.py results.csv out_prefix
CSV columns: panel (comp|fix), r, condition, value (fraction), n,
             ci_low, ci_high (optional, fractions).
Every bar in a group (panel and r) must have the same n, which is shown under
the group. The script stops with an error if a group mixes denominators.
Build the CSV with: python -m maraabsp.experiments.h1_figure_data
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "pdf.fonttype": 42,
})

STYLE = {  # validated categorical slots (light); hatching = secondary encoding
    "ABSP": ("#4a4a4a", ""),
    "Random compression": ("#bdbdbd", "////"),
    "Oracle (upper bound)": ("#257de0", ""),
    "Constraint placebo": ("#f47230", "////"),
    "Non-gold placebo": ("#00b894", "...."),
}

def panel(ax, d, order, ylabel, title):
    rs = sorted(d["r"].unique())
    if set(d["condition"]) != set(order) or d.duplicated(["r", "condition"]).any() or len(d) != len(rs) * len(order):
        raise ValueError(f"{title}: each group needs exactly one row for each of {order}")
    ns = []
    for r in rs:
        n = d.loc[d["r"] == r, "n"].unique()
        if len(n) != 1 or pd.isna(n[0]):
            raise ValueError(f"{title}, r={r}: mixed or missing denominators {sorted(n)}")
        ns.append(int(n[0]))
    x = np.arange(len(rs))
    w = 0.8 / len(order)
    for k, cond in enumerate(order):
        sub = d[d["condition"] == cond].set_index("r").reindex(rs)
        color, hatch = STYLE[cond]
        pos = x - 0.4 + w * (k + 0.5)
        ax.bar(pos, sub["value"] * 100, width=w - 0.02, color=color,
               hatch=hatch, edgecolor="white", linewidth=0.6, label=cond, zorder=2)
        if sub["ci_low"].notna().all():
            lo = (sub["value"] - sub["ci_low"]) * 100
            hi = (sub["ci_high"] - sub["value"]) * 100
            ax.errorbar(pos, sub["value"] * 100, yerr=[lo, hi], fmt="none",
                        ecolor="#333333", elinewidth=0.7, capsize=2, zorder=3)
        tops = sub["ci_high"].fillna(sub["value"])
        for p, v, top in zip(pos, sub["value"], tops):
            if pd.isna(v):
                continue
            ax.text(p, top * 100 + 1.5, f"{v*100:.0f}", ha="center", va="bottom",
                    fontsize=7.5, color="#222222")
    ax.set_xticks(x, [f"$r={r}$\n$n={n}$" for r, n in zip(rs, ns)])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, columnspacing=1.2, handlelength=1.6)

def main(csv, out):
    d = pd.read_csv(csv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.3))
    panel(a, d[d.panel == "comp"], ["ABSP", "Random compression"],
          "Cases with $e_{\\mathrm{comp}}=1$ (%)", "(a) Compression-induced errors")
    panel(b, d[d.panel == "fix"],
          ["Oracle (upper bound)", "Constraint placebo", "Non-gold placebo"],
          "Matched errors corrected (%)", "(b) Recovery of matched ABSP errors")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
