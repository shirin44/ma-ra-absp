"""EXPLORATORY (designed after feasibility checks 1 and 2 had been seen; CPU only, no model runs; p5_cal eval cases, not test data).

Holistic 7B decision (full policy, stored H2 calibration run) + a veto committee: the 3B and 7B rule checkers from feasibility check 1.
A rule counts as a veto only if BOTH checkers say it is not met (VIOLATED or MISSING). A vetoed approval is escalated, never denied.
Compared with the same 7B using only a p(A) threshold."""
import json

import numpy as np

from ..decision.loss import decide_argmax, loss_matrix
from ..decision.model import probs

L = loss_matrix(c_UA=10, c_IR=2, c_UD=2, c_UE=1)


def main():
    a = {r["id"]: r for r in map(json.loads, open("results/feasibility_cert/check_Qwen2.5-3B-Instruct_p3_eval.jsonl"))}
    b = {r["id"]: r for r in map(json.loads, open("results/feasibility_cert/check_Qwen2.5-7B-Instruct_p1_eval.jsonl"))}
    base = {r["id"]: r for r in map(json.loads, open("results/phase5/qwen7b_p5/calibration.jsonl"))}
    ids = list(a)
    ys = np.array([a[i]["y"] for i in ids])
    P = np.array([[probs(base[i]["logp"])[k] for k in "ADI"] for i in ids])

    def stats(name, ds):
        ds = np.array(ds)
        print(f"{name:45s} valid approved {np.mean(ds[ys == 'A'] == 'A'):.2f} | missing-info escalated {np.mean(ds[ys == 'I'] == 'H'):.2f} | "
              f"unsafe approvals {np.mean((ds == 'A') & (ys != 'A')):.3f} | loss {np.mean([L[y][d] for y, d in zip(ys, ds)]):.3f}")

    def veto(i):
        return any(u3["pred"] != "MET" and u7["pred"] != "MET" for u3, u7 in zip(a[i]["units"], b[i]["units"]))
    stats("always escalate", ["H"] * len(ids))
    for t in (0.5, 0.99, 0.9999, 0.99999):
        stats(f"7B, approve if p(A) >= {t}", ["A" if p[0] >= t else ("D" if p.argmax() == 1 else "H") for p in P])
    stats("7B argmax + joint veto (escalate)", [("H" if d == "A" and veto(i) else d) for d, i in
                                                 zip([decide_argmax(probs(base[i]["logp"])) for i in ids], ids)])


if __name__ == "__main__":
    main()
