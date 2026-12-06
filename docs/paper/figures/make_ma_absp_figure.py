"""Method overview figure for MA-ABSP (two-round budget auction). Run: python docs/paper/figures/make_ma_absp_figure.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46)
ax.axis("off")


def box(x, y, w, h, text, fc="#f2f2f2", ec="0.3", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2, text=None, dy=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=0.8, color="0.2", linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", va="bottom", fontsize=7.5, color="0.15")


# document and chunk agents
box(1, 17, 11, 12, "Long\ndocument\n(~4,500\nwords)", fc="white")
for k, y in enumerate((34, 24, 14, 4)):
    label = f"Chunk agent {k + 1}" if k < 3 else "Chunk agent $K$"
    box(18, y, 17, 7, label + "\nsees only its chunk", fc="#dbe9f6", ec="#2b6cb0")
    arrow(12.3, 23, 17.6, y + 3.5, style="-")
ax.text(26.5, 12.4, "· · ·", ha="center", va="center", fontsize=9, rotation=90)
# auctioneer
box(45, 17, 17, 12, "Auctioneer\nowns budget $B$\nsets price $\\lambda$:\nkeep $w$ iff $b_c s_w \\geq \\lambda$", fc="#fdebd0", ec="#b7791f", bold=False)
for y in (37.5, 27.5, 17.5, 7.5):
    arrow(35.4, y, 44.6, 23.5 + (y - 22) * 0.12, style="-|>")
ax.text(40, 6.0, "bids $b_c$,\nword offers", ha="center", fontsize=7.5, color="0.15")
# decider
box(72, 17, 15, 12, "Decider (7B)\nreads only the\nevidence bought", fc="#e3f2e1", ec="#2f855a")
arrow(62.4, 23, 71.6, 23, "evidence", dy=0.8)
box(90, 19.5, 9, 7, "Answer", fc="white")
arrow(87.4, 23, 89.6, 23)
# round-2 feedback
ax.annotate("", xy=(26.5, 42.5), xytext=(79.5, 29.6), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#c53030", ls="--",
                                                                       connectionstyle="angle,angleA=90,angleB=180,rad=0"))
ax.text(56, 43.3, "Round 2: \"it is B or D\" + evidence already bought; agents rebid only for new, separating evidence",
        ha="center", fontsize=7.5, color="#c53030")
ax.text(53.5, 13.5, "Round 1: half of $B$.   Round 2: the rest.", ha="center", fontsize=7.5, color="0.25")
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"docs/paper/figures/fig_ma_absp.{ext}", dpi=300, **({"metadata": {"Creator": None, "Producer": None}} if ext == "pdf" else {}))
