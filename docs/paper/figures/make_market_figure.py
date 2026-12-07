"""Method figure for MA-ABSP (one-round sentence market). Run: python docs/paper/figures/make_market_figure.py
Illustrative only: the bids and densities drawn here are made-up example values, not results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 3.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")
BLUE, ORANGE, GREEN = ("#dbe9f6", "#2b6cb0"), ("#fdebd0", "#b7791f"), ("#e3f2e1", "#2f855a")


def box(x, y, w, h, text, col=("#f2f2f2", "0.3"), fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col[0], ec=col[1], lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.25, fontsize=fs)


def arrow(x1, y1, x2, y2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=0.8, color="0.2"))


box(0.5, 15, 10, 14, "Long\ndocument\n($n$ words)", ("white", "0.3"))
bids = (0.91, 0.08, 0.64, 0.12)
for k, (y, b) in enumerate(zip((35, 25, 15, 5), bids)):
    label = f"Agent {k + 1}" if k < 3 else "Agent $|C|$"
    box(15, y, 16, 6.5, f"{label}: reads one\nchunk, bids $b_c$ = {b:.2f}", BLUE, 7.8)
    arrow(10.9, 22, 14.6, y + 3.2, "-")
ax.text(23, 12.6, "· · ·", ha="center", va="center", fontsize=9, rotation=90)
# densities: sentence bars per chunk, price line
x0, base = 38, 6
dens = [(0.91, [0.9, 2.4, 0.4, 1.6]), (0.08, [2.0, 0.6, 1.1]), (0.64, [1.2, 3.0, 0.5, 0.9]), (0.12, [1.8, 0.7])]
lam = 1.0
x = x0
for b, rs in dens:
    for r in rs:
        h = b * r * 9
        bought = b * r >= lam
        ax.add_patch(Rectangle((x, base), 1.6, h, fc=GREEN[1] if bought else "0.8", ec="none"))
        x += 2.0
    x += 1.2
ax.plot([x0 - 0.8, x - 0.6], [base + lam * 9] * 2, color=ORANGE[1], lw=1, ls="--")
ax.text(x - 0.4, base + lam * 9, r"price $\lambda$", va="center", fontsize=7.8, color=ORANGE[1])
ax.plot([x0 - 0.8, x - 0.6], [base, base], color="0.3", lw=0.6)
ax.text((x0 + x) / 2, base - 2.6, r"sentence density $d_i = b_c \cdot r_i$ (grouped by chunk)", ha="center", fontsize=7.8)
ax.text((x0 + x) / 2, 40.5, "Market: buy whole sentences in decreasing density\nuntil the budget $B$ is spent (each chunk at most half)",
        ha="center", fontsize=7.8, linespacing=1.25)
for y in (38.2, 28.2, 18.2, 8.2):
    arrow(31.4, y, 37, 21, "-|>")
box(80, 15, 11, 14, "Decider\nreads only\nthe bought\nsentences", GREEN, 8)
arrow(x + 7.5, 22, 79.6, 22)
box(94, 19, 5.5, 6, "Answer", ("white", "0.3"), 7.8)
arrow(91.4, 22, 93.6, 22)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"docs/paper/figures/fig_market.{ext}", dpi=300, **({"metadata": {"Creator": None, "Producer": None}} if ext == "pdf" else {}))
