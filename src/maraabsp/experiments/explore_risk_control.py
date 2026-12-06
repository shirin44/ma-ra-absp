"""EXPLORATORY idea screening (no model runs, CPU only): conformal risk control on approvals, per method and for unanimous approval.

Uses the H3b test rows (results/phase6b/qwen7b_p6b/test.jsonl), which were already seen; nothing here is a test of anything.
For each of R random splits of the clusters into calibration and evaluation halves, the approval threshold tau is the smallest value whose
conformal-adjusted unsafe-approval rate on the calibration half, (n R_hat + 1) / (n + 1), is at most alpha (Angelopoulos et al., Conformal
Risk Control). A case is approved if its score >= tau; otherwise it is denied if the argmax status is D, else escalated."""
import json
from collections import defaultdict

import numpy as np

from ..decision.loss import loss_matrix
from ..decision.model import probs

L = loss_matrix(c_UA=10, c_IR=2, c_UD=2, c_UE=1)


def load():
    by = defaultdict(dict)
    for r in map(json.loads, open("results/phase6b/qwen7b_p6b/test.jsonl")):
        by[r["id"]][r["method"]] = r
    return by


def run(alpha=0.05, R=300, seed=0):
    by = load()
    ids = list(by)
    cl = np.array([by[i]["Full context (B0)"]["cluster"] for i in ids])
    y = np.array([by[i]["Full context (B0)"]["y"] for i in ids])
    P = {m: np.array([probs(by[i][m]["logp"]) for i in ids]) for m in ("Full context (B0)", "ABSP (B2)", "P1 (no challengers)",
                                                                     "Chain of Agents (B6)", "Decide-Challenge", "Oracle (gold labels)")}
    P = {m: np.array([[p["A"], p["D"], p["I"]] for p in v]) for m, v in P.items()}
    scores = {m: (v[:, 0], v.argmax(1)) for m, v in P.items()}
    views = ["Full context (B0)", "ABSP (B2)", "P1 (no challengers)"]
    scores["Unanimous: min p(A) over full, ABSP, P1"] = (np.min([P[m][:, 0] for m in views], 0), P["Full context (B0)"].argmax(1))
    scores["Unanimous: min p(A) over ABSP, P1 (no full context)"] = (np.min([P[m][:, 0] for m in views[1:]], 0), P["P1 (no challengers)"].argmax(1))
    uc = np.unique(cl)
    rng = np.random.default_rng(seed)
    out = {}
    for name, (s, am) in scores.items():
        res = []
        for _ in range(R):
            cal = np.isin(cl, rng.choice(uc, len(uc) // 2, replace=False))
            ev = ~cal
            n = cal.sum()
            bad = (y != "A")
            tau = 1.0 + 1e-9
            for t in np.sort(np.unique(s[cal]))[::-1]:          # lower the threshold while the adjusted risk stays <= alpha
                if ((bad & cal & (s >= t)).sum() + 1) / (n + 1) <= alpha:
                    tau = t
                else:
                    break
            d = np.where(s >= tau, "A", np.where(am == 1, "D", "H"))
            e = ev
            res.append([np.mean([L[a][b] for a, b in zip(y[e], d[e])]), np.mean(d[e] != "H"), np.mean((d[e] == "A") & (y[e] != "A")),
                        np.mean(d[e][y[e] == "A"] == "A"), np.mean((d[e] == "D") & (y[e] != "D"))])
        r = np.array(res)
        out[name] = {"loss": r[:, 0].mean(), "coverage": r[:, 1].mean(), "unsafe approval": r[:, 2].mean(),
                     "A approved": r[:, 3].mean(), "wrong denial": r[:, 4].mean()}
    esc = np.mean([L[a]["H"] for a in y])
    return esc, out


if __name__ == "__main__":
    for alpha in (0.02, 0.05, 0.10):
        esc, out = run(alpha)
        print(f"\nalpha = {alpha}  (always escalate loss {esc:.3f})")
        for k, v in out.items():
            print(f"  {k:52s} loss {v['loss']:.3f}  coverage {v['coverage']:.2f}  unsafe {v['unsafe approval']:.3f}  A approved {v['A approved']:.2f}  wrong denial {v['wrong denial']:.3f}")
