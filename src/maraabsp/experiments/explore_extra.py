"""EXPLORATORY, designed after study 5 and explore_rr / explore_oracle (not pre-registered). Two questions on study 5's 594
DetectiveQA questions, with study 5's decider, prompts and budgets:

  1. Small agents: can 0.5B agents (Qwen2.5-0.5B-Instruct, study 4's small bidder) replace the 3B agents? This targets the cost
     finding (dense + reranker matched the market at about a third of its compute). Methods: market05 (sentence market, BM25
     relevance, cap 0.5), bids_only05 (whole chunks by bid), market_rr05 (density = 0.5B bid x reranker probability of the passage).
  2. Complementarity: hybrid = the 3B market's selection at half the budget, then the reranker's best passages (stored
     explore_rr scores over all passages) up to the full budget. The market and dense + reranker answer different questions
     correctly, so their evidence may combine.

  python -m maraabsp.experiments.explore_extra run [--debug]   -> results/explore_extra/main.jsonl (resumes after a restart)
  python -m maraabsp.experiments.explore_extra report          -> results/explore_extra/REPORT.md, summary.json
Baselines are read from study 5 Part A and explore_rr rows. Any gain is optimistic (designed after seeing these questions)."""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from ..decision.model import DecisionModel
from .explore_rr import OUT as RR, SEED, boot_diff, sentence_rel
from .feasibility_quality import chunks
from .mabsp_study import DEVICE, LABELS3, SMALL, bm25_scores, git_rev
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4, DECIDER, PASSAGE_WORDS, fill_units, words_of
from .mabsp_study5 import OUT as S5, Study5, append_rows, build_items, debug_items, fetch_dqa

OUT = "results/explore_extra"
METHODS = ("market05", "bids_only05", "market_rr05", "hybrid")


def hybrid_sel(x, kept_half, ps, rr, B):
    """The given selection (word positions) first, then whole passages in decreasing reranker score up to B words."""
    keep = {i for i, _ in kept_half}
    used = sum(len(x["sents"][i].split()) for i in keep)
    for k in sorted(range(len(ps)), key=lambda k: (-rr[k], k)):
        ss = [i for i in ps[k] if i not in keep]
        n = sum(len(x["sents"][i].split()) for i in ss)
        if ss and used + n <= B:
            keep |= set(ss)
            used += n
    return words_of(x["sents"], keep)


class Extra:
    def __init__(self, decider, small):
        self.st = Study5(decider, small, None, None)

    def item(self, x, bids3, rr):
        sents = x["sents"]
        cs, ps = chunks(sents), chunks(sents, PASSAGE_WORDS)
        if len(bids3) != len(cs) or len(rr) != len(ps):
            raise ValueError(f"{x['id']}: stored bids or reranker scores do not match the chunks")
        bm = bm25_scores(sents, x["qtext"])
        b05, tok = self.st.p_units(x, cs)
        rel = sentence_rel(len(sents), ps, np.asarray(rr, float))
        row = {"id": x["id"], "cluster": x["cluster"], "source": x["source"], "y": x["y"], "clues": len(x["clues"]),
               "bids05": [round(b, 6) for b in b05], "tokens": {"bids05": tok}, "methods": {}}
        for B in BUDGETS4:
            self.st._record(row, x, "market05", B, sentence_market(sents, cs, b05, bm, B)[0])
            self.st._record(row, x, "bids_only05", B, fill_units(sents, cs, b05, B))
            self.st._record(row, x, "market_rr05", B, sentence_market(sents, cs, b05, rel, B)[0])
            self.st._record(row, x, "hybrid", B, hybrid_sel(x, sentence_market(sents, cs, bids3, bm, B // 2)[0], ps, rr, B))
        return row


def run(a, ex=None, items=None, bids=None, rr=None, out=None):
    out = pathlib.Path(out or (OUT + "_debug" if a.debug else OUT))
    out.mkdir(parents=True, exist_ok=True)
    if items is not None:
        pass
    elif a.debug:
        items = debug_items(2)
        g = np.random.default_rng(SEED)
        bids = {x["id"]: list(g.random(len(chunks(x["sents"])))) for x in items}
        rr = {x["id"]: list(g.random(len(chunks(x["sents"], PASSAGE_WORDS)))) for x in items}
    else:
        items = build_items(fetch_dqa())[0]
        bids = {r["id"]: r["bids"] for r in map(json.loads, open(pathlib.Path(S5) / "main_a.jsonl"))}
        rr = {r["id"]: r["rr"] for r in map(json.loads, open(pathlib.Path(RR) / "main.jsonl"))}
        items = [x for x in items if x["id"] in bids and x["id"] in rr]
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "debug": a.debug, "items": len(items),
                   "decider": DECIDER, "small_agent": SMALL, "methods": METHODS, "budgets": BUDGETS4,
                   "note": "exploratory; designed after study 5, explore_rr and explore_oracle"}, open(meta, "w"), indent=1)
    ex = ex or Extra(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), DecisionModel(SMALL, LABELS3, max_input_tokens=16000))
    append_rows(out / "main.jsonl", items, lambda x: ex.item(x, bids[x["id"]], rr[x["id"]]), "extra")
    m = json.load(open(meta))
    m["end"], m["rows"] = time.strftime("%Y-%m-%d %H:%M:%S"), sum(1 for _ in open(out / "main.jsonl"))
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def report(root=OUT, s5=S5, rr_root=RR):
    root = pathlib.Path(root)
    X = {r["id"]: r for r in map(json.loads, open(root / "main.jsonl"))}
    A = {r["id"]: r for r in map(json.loads, open(pathlib.Path(s5) / "main_a.jsonl"))}
    E = {r["id"]: r for r in map(json.loads, open(pathlib.Path(rr_root) / "main.jsonl"))}
    ids = [i for i in A if i in X and i in E]
    cl = [A[i]["cluster"] for i in ids]
    src = {**{m: X for m in METHODS}, **{m: A for m in ("market", "bids_only", "dense_rerank", "bm25")}, "market_rr": E, "rerank_all": E}

    def acc(m, B=None):
        return [np.mean([src[m][i]["methods"][f"{m}@{b}"]["pred"] == A[i]["y"] for b in ([B] if B else BUDGETS4)]) for i in ids]

    def clue(m):
        return [np.mean([src[m][i]["methods"][f"{m}@{b}"]["clues_kept"] / A[i]["clues"] if A[i]["clues"] else 0 for b in BUDGETS4]) for i in ids]
    S = {"n": len(ids), "novels": len(set(cl)), "accuracy": {}, "clue_recall": {}, "diff": {},
         "bid_tokens": {"3b": float(np.mean([A[i]["tokens"]["bids"] for i in ids])), "05b": float(np.mean([X[i]["tokens"]["bids05"] for i in ids]))}}
    for m in src:
        S["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
        S["clue_recall"][m] = 100 * float(np.mean(clue(m)))
    pairs = [("market05", "market"), ("bids_only05", "bids_only"), ("market_rr05", "market_rr"), ("market05", "dense_rerank"),
             ("bids_only05", "dense_rerank"), ("market_rr05", "dense_rerank"), ("hybrid", "dense_rerank"), ("hybrid", "market"),
             ("hybrid", "rerank_all")]
    for p, q in pairs:
        S["diff"][f"{p} - {q}"] = {"pooled": [100 * v for v in boot_diff(acc(p), acc(q), cl)],
                                   **{str(B): [100 * v for v in boot_diff(acc(p, B), acc(q, B), cl)] for B in BUDGETS4},
                                   "clue_recall": [100 * v for v in boot_diff(clue(p), clue(q), cl)]}
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    L = ["# Exploratory: small agents and a market + reranker hybrid (DetectiveQA)", "",
         "Generated by `explore_extra.py` from the raw rows. **Exploratory, designed after study 5, explore_rr and explore_oracle on the same "
         f"questions: gains are optimistic.** 95% paired cluster bootstrap by novel (seed {SEED}). {S['n']} questions on {S['novels']} novels.", "",
         "- `market05`, `bids_only05`, `market_rr05`: as `market`, `bids_only`, `market_rr` but with 0.5B agents (Qwen2.5-0.5B-Instruct).",
         "- `hybrid`: the 3B market's selection at half the budget, then the reranker's best passages up to the budget.",
         f"- Agent tokens read per question: 3B {S['bid_tokens']['3b']:,.0f}; 0.5B {S['bid_tokens']['05b']:,.0f} "
         "(compute proxy: multiply by 3 and 0.5 billion parameters).", "",
         "| Method | 2000 words | 4000 words | 8000 words | Pooled | Clue recall |", "|---|---|---|---|---|---|"]
    for m in sorted(src, key=lambda m: -S["accuracy"][m]["pooled"]):
        a = S["accuracy"][m]
        L.append(f"| {m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} | {S['clue_recall'][m]:.1f}% |")
    L += ["", "Differences (points; accuracy pooled and per budget; clue recall):", ""]
    for k, v in S["diff"].items():
        L.append(f"- **{k}:** pooled {f(v['pooled'])}; @2000 {f(v['2000'])}; @4000 {f(v['4000'])}; @8000 {f(v['8000'])}; clue recall {f(v['clue_recall'])}")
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
