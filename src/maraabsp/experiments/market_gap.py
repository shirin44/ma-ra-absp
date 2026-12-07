"""Post-hoc, descriptive (not pre-registered): how close the whole-sentence market comes to the optimum of its LP relaxation on
real data (docs/theory_sentence_market.md, Proposition 2). Uses study 3's QuALITY test rows (stored 3B bids) and recomputes
BM25 relevance exactly as the market did.

  python -m maraabsp.experiments.market_gap  -> results/market_gap/summary.json"""
import json
import pathlib

import numpy as np

from ..compression import evidence as ev
from .feasibility_quality import chunks, fetch, questions
from .mabsp_study import BUDGETS, MAX_SHARE, bm25_scores
from .mabsp_study2 import sentence_market
from .mabsp_study3 import split_train

OUT = pathlib.Path("results/market_gap")


def lp_value(sents, cs, bids, rel, B, cap=MAX_SHARE):
    """Optimum of the LP relaxation: fractional greedy by density (Proposition 1)."""
    items = sorted(((bids[ci] * rel[i], i, ci) for ci, c in enumerate(cs) for i in c), key=lambda t: (-t[0], t[1]))
    capw = {ci: cap * sum(len(sents[i].split()) for i in c) for ci, c in enumerate(cs)}
    used, per, v = 0.0, {}, 0.0
    for d, i, ci in items:
        t = max(0.0, min(len(sents[i].split()), B - used, capw[ci] - per.get(ci, 0.0)))
        v += d * t
        used += t
        per[ci] = per.get(ci, 0.0) + t
    return v


def main():
    rows = {json.loads(s)["id"]: json.loads(s) for s in open("results/mabsp_study3/quality_test.jsonl")}
    tr = fetch("train")
    _, test = split_train(tr)
    qs = questions([a for a in tr if a["article_id"] in test], 10 ** 6)
    ratio, smax = {b: [] for b in BUDGETS}, []
    for q in qs:
        r = rows.get(q["id"])
        if r is None:
            continue
        sents = q["sents"]
        cs = chunks(sents)
        assert len(cs) == len(r["bids"]), q["id"]
        rel = bm25_scores(sents, q["question"] + " " + " ".join(q["options"]))
        n = sum(len(s.split()) for s in sents)
        smax.append(max(len(s.split()) for s in sents))
        for b in BUDGETS:
            B = ev.n_keep(n, b)
            keep, _ = sentence_market(sents, cs, r["bids"], rel, B)
            d = {i: r["bids"][ci] * rel[i] for ci, c in enumerate(cs) for i in c}
            g = sum(d[i] for (i, _j) in keep)
            lp = lp_value(sents, cs, r["bids"], rel, B)
            ratio[b].append(g / lp if lp > 0 else 1.0)
    allr = np.concatenate([np.array(v) for v in ratio.values()])
    S = {"note": "post-hoc, descriptive; study 3 QuALITY test rows; bids as stored (4 decimals)", "items": len(ratio[BUDGETS[0]]),
         "mean_ratio": float(allr.mean()), "min_ratio": float(allr.min()), "p05_ratio": float(np.percentile(allr, 5)),
         "share_at_least_99": float(np.mean(allr >= 0.99)),
         "by_budget": {str(b): {"mean": float(np.mean(v)), "min": float(np.min(v))} for b, v in ratio.items()},
         "longest_sentence_median": float(np.median(smax))}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
