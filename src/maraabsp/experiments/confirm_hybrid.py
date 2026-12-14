"""CONFIRMATORY test of the hybrid selector on InfiniteBench (plan: plans/HYBRID_CONFIRM.md, tag hybrid-registered; H18).
The hybrid was designed on DetectiveQA (explore_extra); here it and the reranker baselines run on study 4's 229 InfiniteBench questions,
which they have never seen. Agent bids are study 4's stored 3B bids (no agent is re-run).

  python -m maraabsp.experiments.confirm_hybrid run [--debug]   -> results/confirm_hybrid/main.jsonl (resumes after a restart)
  python -m maraabsp.experiments.confirm_hybrid report          -> results/confirm_hybrid/REPORT.md, summary.json"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from ..decision.model import DecisionModel
from .explore_extra import hybrid_sel
from .feasibility_quality import chunks, keep_words
from .mabsp_study import DEVICE, LABELS3, bm25_scores, git_rev
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4, DECIDER, OUT as S4, PASSAGE_WORDS, Dense, fill_units, fetch_infbench, to_items
from .mabsp_study5 import DENSE_TOPK, Reranker, Study5, append_rows

OUT = "results/confirm_hybrid"
METHODS = ("hybrid", "dense_rerank", "rerank_all", "market_r")
SEED = 20261214


class Confirm:
    def __init__(self, decider, dense, reranker):
        self.st, self.dense, self.rr = Study5(decider, None, None, None), dense, reranker

    def record(self, row, x, name, B, kept):
        assert len(kept) <= B, name
        pred, lp, t = self.st.decide(x, keep_words(x["sents"], kept))
        row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}

    def item(self, x, bids):
        sents = x["sents"]
        cs, ps = chunks(sents), chunks(sents, PASSAGE_WORDS)
        if len(bids) != len(cs):
            raise ValueError(f"{x['id']}: {len(bids)} stored bids for {len(cs)} chunks")
        texts = [" ".join(sents[i] for i in p) for p in ps]
        bm = bm25_scores(sents, x["qtext"])
        rr = self.rr.scores(x["qtext"], texts)                                   # all passages
        dn = self.dense.scores(x["cluster"], texts, x["qtext"])
        top = [int(k) for k in np.argsort(-np.asarray(dn), kind="stable")[:DENSE_TOPK]]
        rk = [rr[k] for k in top]                                                # same reranker scores as rerank over top-K only
        row = {"id": x["id"], "cluster": x["cluster"], "y": x["y"], "passages": len(ps), "methods": {}}
        for B in BUDGETS4:
            self.record(row, x, "hybrid", B, hybrid_sel(x, sentence_market(sents, cs, bids, bm, B // 2)[0], ps, rr, B))
            self.record(row, x, "dense_rerank", B, fill_units(sents, [ps[k] for k in top], rk, B))
            self.record(row, x, "rerank_all", B, fill_units(sents, ps, rr, B))
            self.record(row, x, "market_r", B, sentence_market(sents, cs, bids, bm, B)[0])
        return row


def run(a, cf=None, items=None, bids=None, out=None):
    out = pathlib.Path(out or (OUT + "_debug" if a.debug else OUT))
    out.mkdir(parents=True, exist_ok=True)
    if items is not None:
        pass
    elif a.debug:
        from .mabsp_study4 import debug_items
        items = debug_items(2)
        bids = {x["id"]: list(np.random.default_rng(SEED).random(len(chunks(x["sents"])))) for x in items}
    else:
        items = to_items(fetch_infbench())[0]
        bids = {r["id"]: r["bids"] for r in map(json.loads, open(pathlib.Path(S4) / "main.jsonl"))}
        items = [x for x in items if x["id"] in bids]
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "debug": a.debug, "items": len(items),
                   "decider": DECIDER, "methods": METHODS, "budgets": BUDGETS4, "plan": "plans/HYBRID_CONFIRM.md (tag hybrid-registered)"},
                  open(meta, "w"), indent=1)
    cf = cf or Confirm(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), Dense(), Reranker())
    append_rows(out / "main.jsonl", items, lambda x: cf.item(x, bids[x["id"]]), "confirm")
    m = json.load(open(meta))
    m["end"], m["rows"] = time.strftime("%Y-%m-%d %H:%M:%S"), sum(1 for _ in open(out / "main.jsonl"))
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def boot(a, b, clusters, n=10000, seed=SEED):
    """Mean of a - b with a 95% paired cluster bootstrap by novel, and the one-sided p = share of bootstrap means <= 0."""
    d, cl = np.asarray(a, float) - np.asarray(b, float), np.asarray(clusters)
    keys = sorted(set(cl))
    idx = [np.flatnonzero(cl == k) for k in keys]
    rng = np.random.default_rng(seed)
    est = np.array([d[np.concatenate([idx[k] for k in rng.choice(len(keys), len(keys))])].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), float(np.mean(est <= 0))


def report(root=OUT, s4=S4):
    root = pathlib.Path(root)
    X = {r["id"]: r for r in map(json.loads, open(root / "main.jsonl"))}
    F = {r["id"]: r for r in map(json.loads, open(pathlib.Path(s4) / "main.jsonl"))}
    ids = [i for i in X if i in F]
    cl = [X[i]["cluster"] for i in ids]
    src = {**{m: X for m in METHODS}, "market (study 4)": F, "dense (study 4)": F, "bm25 (study 4)": F}
    key = lambda m: m.split(" ")[0]

    def acc(m, B=None):
        return [np.mean([src[m][i]["methods"][f"{key(m)}@{b}"]["pred"] == X[i]["y"] for b in ([B] if B else BUDGETS4)]) for i in ids]
    S = {"n": len(ids), "novels": len(set(cl)), "accuracy": {}, "diff": {}}
    for m in src:
        S["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
    pairs = [("hybrid", "dense_rerank"), ("hybrid", "market_r"), ("hybrid", "rerank_all"), ("rerank_all", "dense_rerank"),
             ("hybrid", "dense (study 4)"), ("hybrid", "bm25 (study 4)"), ("market_r", "dense_rerank")]
    for p, q in pairs:
        S["diff"][f"{p} - {q}"] = {"pooled": [100 * v for v in boot(acc(p), acc(q), cl)[:3]],
                                   **{str(B): [100 * v for v in boot(acc(p, B), acc(q, B), cl)[:3]] for B in BUDGETS4}}
    e, lo, hi, p = boot(acc("hybrid"), acc("dense_rerank"), cl)
    S["H18"] = {"est": 100 * e, "lo": 100 * lo, "hi": 100 * hi, "p": p, "supported": p < 0.05}
    S["market_r_agrees_with_study4"] = float(np.mean([X[i]["methods"][f"market_r@{b}"]["pred"] == F[i]["methods"][f"market@{b}"]["pred"]
                                                      for i in ids for b in BUDGETS4]))
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    H = S["H18"]
    L = ["# Confirmatory: the hybrid selector on InfiniteBench (H18)", "",
         "Generated by `confirm_hybrid.py` from the raw rows. Plan `plans/HYBRID_CONFIRM.md` (tag `hybrid-registered`, committed before any row). "
         f"{S['n']} questions on {S['novels']} novels; 14B decider; 95% paired cluster bootstrap by novel (seed {SEED}).", "",
         f"**H18: hybrid − dense_rerank (pooled) = {H['est']:+.1f} [{H['lo']:+.1f}, {H['hi']:+.1f}] points, one-sided p = {H['p']:.4f} -> "
         f"{'SUPPORTED' if H['supported'] else 'NOT SUPPORTED'}**", "",
         f"Check: the re-run market agrees with study 4's market on {100 * S['market_r_agrees_with_study4']:.1f}% of decisions (bids stored rounded).", "",
         "| Method | 2000 words | 4000 words | 8000 words | Pooled |", "|---|---|---|---|---|"]
    for m in sorted(src, key=lambda m: -S["accuracy"][m]["pooled"]):
        a = S["accuracy"][m]
        L.append(f"| {m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} |")
    L += ["", "Secondary differences (descriptive; points, pooled then per budget):", ""]
    for k, v in S["diff"].items():
        L.append(f"- **{k}:** pooled {f(v['pooled'])}; @2000 {f(v['2000'])}; @4000 {f(v['4000'])}; @8000 {f(v['8000'])}")
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    run(a) if a.step == "run" else report()


if __name__ == "__main__":
    main()
