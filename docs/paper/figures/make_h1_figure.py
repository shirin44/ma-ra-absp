"""Figure: compression-induced errors and targeted recovery (H1).

Usage: python make_h1_figure.py results.csv out_prefix
CSV columns: panel (comp|fix), r, condition, value (fraction), n,
             ci_low, ci_high (optional, fractions).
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
    "Oracle (critical clause)": ("#257de0", ""),
    "Constraint placebo": ("#f47230", "////"),
    "Non-critical placebo": ("#00b894", "...."),
}

def panel(ax, d, order, ylabel, title):
    rs = sorted(d["r"].unique())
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
        for p, v in zip(pos, sub["value"]):
            ax.text(p, v * 100 + 1.5, f"{v*100:.0f}", ha="center", va="bottom",
                    fontsize=7.5, color="#222222")
    ax.set_xticks(x, [f"$r={r}$" for r in rs])
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, columnspacing=1.2, handlelength=1.6)

def main(csv, out):
    d = pd.read_csv(csv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    panel(a, d[d.panel == "comp"], ["ABSP", "Random compression"],
          "Cases with $e_{\\mathrm{comp}}=1$ (%)", "(a) Compression-induced errors")
    panel(b, d[d.panel == "fix"],
          ["Oracle (critical clause)", "Constraint placebo", "Non-critical placebo"],
          "Errors corrected (%)", "(b) Recovery of ABSP errors")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
