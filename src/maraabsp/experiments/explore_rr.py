"""EXPLORATORY, designed after study 5's results (not pre-registered): does the market improve when its relevance score is the
cross-encoder reranker instead of BM25? Same DetectiveQA questions, decider, prompts, budgets and stored chunk bids as study 5 Part A.

  python -m maraabsp.experiments.explore_rr run [--debug]      -> results/explore_rr/main.jsonl (raw rows; resumes after a restart)
  python -m maraabsp.experiments.explore_rr report             -> results/explore_rr/REPORT.md, summary.json
  python -m maraabsp.experiments.explore_rr oracle [--debug]   -> results/explore_oracle/main.jsonl (gold-evidence oracle)
  python -m maraabsp.experiments.explore_rr oracle_report      -> results/explore_oracle/REPORT.md, summary.json

Methods (each at 2000 / 4000 / 8000 words):
  market_rr   sentence market (Algorithm 1, cap 0.5) with density = chunk bid x reranker score of the sentence's passage
  rerank_all  reranker over ALL passages (no dense pre-filter), best passages first: separates the effect of the bids from the
              effect of reranking every passage instead of study 5's dense top-200
The comparison baselines (dense_rerank, market, bm25, ...) are read from study 5's rows for the same questions. Because this was
designed after seeing study 5 on the same questions, any gain is optimistic and must be reported as exploratory."""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from ..decision.model import DecisionModel
from .feasibility_quality import chunks
from .mabsp_study import DEVICE, LABELS3, git_rev
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4, DECIDER, PASSAGE_WORDS, fill_units
from .mabsp_study5 import OUT as S5, Reranker, Study5, append_rows, build_items, debug_items, fetch_dqa

OUT = "results/explore_rr"
METHODS = ("market_rr", "rerank_all")
SEED = 20261213


def to_unit(scores):
    """Reranker scores as probabilities in [0, 1] (sentence-transformers already applies a sigmoid to this one-label model; if raw
    logits are ever returned, apply it here). The market needs non-negative relevance."""
    s = np.asarray(scores, float)
    return s if s.size == 0 or (s.min() >= 0 and s.max() <= 1) else 1 / (1 + np.exp(-s))


def sentence_rel(n_sents, ps, pscore):
    rel = np.zeros(n_sents)
    for k, p in enumerate(ps):
        rel[p] = pscore[k]
    return rel


class Explore:
    def __init__(self, decider, reranker):
        self.st, self.rr = Study5(decider, None, None, reranker), reranker

    def item(self, x, bids):
        sents = x["sents"]
        cs, ps = chunks(sents), chunks(sents, PASSAGE_WORDS)
        if len(bids) != len(cs):
            raise ValueError(f"{x['id']}: {len(bids)} stored bids for {len(cs)} chunks")
        raw = self.rr.scores(x["qtext"], [" ".join(sents[i] for i in p) for p in ps])
        pu = to_unit(raw)
        rel = sentence_rel(len(sents), ps, pu)
        row = {"id": x["id"], "cluster": x["cluster"], "source": x["source"], "y": x["y"], "passages": len(ps), "clues": len(x["clues"]),
               "rr": [round(float(v), 5) for v in pu], "methods": {}}
        for B in BUDGETS4:
            self.st._record(row, x, "market_rr", B, sentence_market(sents, cs, bids, rel, B)[0])
            self.st._record(row, x, "rerank_all", B, fill_units(sents, ps, raw, B))
        return row


def run(a, ex=None, items=None, bids=None, out=None):
    out = pathlib.Path(out or (OUT + "_debug" if a.debug else OUT))
    out.mkdir(parents=True, exist_ok=True)
    if items is not None:
        pass
    elif a.debug:
        items = debug_items(2)
        bids = {x["id"]: list(np.random.default_rng(SEED).random(len(chunks(x["sents"])))) for x in items}
    else:
        items = build_items(fetch_dqa())[0]
        bids = {r["id"]: r["bids"] for r in map(json.loads, open(pathlib.Path(S5) / "main_a.jsonl"))}
        items = [x for x in items if x["id"] in bids]
    meta = out / "meta.json"
    m = json.load(open(meta)) if meta.exists() else {"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE,
                                                      "debug": a.debug, "items": len(items), "decider": DECIDER, "methods": METHODS,
                                                      "budgets": BUDGETS4, "note": "exploratory; designed after study 5 results"}
    if "end" in m:
        m.setdefault("resumed", []).append({"git": git_rev(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    json.dump(m, open(meta, "w"), indent=1)
    ex = ex or Explore(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), Reranker())
    append_rows(out / "main.jsonl", items, lambda x: ex.item(x, bids[x["id"]]), "rr")
    m = json.load(open(meta))
    m["end"], m["rows"] = time.strftime("%Y-%m-%d %H:%M:%S"), sum(1 for _ in open(out / "main.jsonl"))
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


# --------------------------------------------------------------------------------------------------------------- report
def boot_diff(a, b, clusters, n=10000, seed=SEED):
    """Mean of a - b (per-question values) with a 95% paired cluster bootstrap by novel."""
    a, b, cl = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    keys = sorted(set(cl))
    idx = {k: np.flatnonzero(cl == k) for k in keys}
    rng, est = np.random.default_rng(seed), []
    d = a - b
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        ii = np.concatenate([idx[keys[k]] for k in pick])
        est.append(d[ii].mean())
    return float(d.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def report(root=OUT, s5=S5):
    root = pathlib.Path(root)
    E = {r["id"]: r for r in map(json.loads, open(root / "main.jsonl"))}
    A = {r["id"]: r for r in map(json.loads, open(pathlib.Path(s5) / "main_a.jsonl"))}
    ids = [i for i in A if i in E]
    cl = [A[i]["cluster"] for i in ids]
    meth = {**{m: E for m in METHODS}, **{m: A for m in ("market", "market_nocap", "bids_only", "dense_rerank", "dense", "llm_rerank", "bm25")}}

    def acc(m, B=None):
        Bs = [B] if B else BUDGETS4
        return [np.mean([meth[m][i]["methods"][f"{m}@{b}"]["pred"] == A[i]["y"] for b in Bs]) for i in ids]

    def clue(m):
        return [np.mean([meth[m][i]["methods"][f"{m}@{b}"]["clues_kept"] / A[i]["clues"] if A[i]["clues"] else 0 for b in BUDGETS4]) for i in ids]

    S = {"n": len(ids), "novels": len(set(cl)), "accuracy": {}, "diff": {}, "clue_recall": {}, "clue_diff": {}}
    for m in meth:
        S["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
        S["clue_recall"][m] = 100 * float(np.mean(clue(m)))
    pairs = [("market_rr", "dense_rerank"), ("market_rr", "market"), ("market_rr", "rerank_all"), ("rerank_all", "dense_rerank"),
             ("market_rr", "bids_only"), ("bids_only", "dense_rerank"), ("market", "market_nocap")]
    for p, q in pairs:
        S["diff"][f"{p} - {q}"] = {"pooled": [100 * v for v in boot_diff(acc(p), acc(q), cl)],
                                   **{str(B): [100 * v for v in boot_diff(acc(p, B), acc(q, B), cl)] for B in BUDGETS4}}
        S["clue_diff"][f"{p} - {q}"] = [100 * v for v in boot_diff(clue(p), clue(q), cl)]
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    L = ["# Exploratory: market with reranker relevance (DetectiveQA)", "",
         "Generated by `explore_rr.py` from the raw rows. **Exploratory and designed after study 5's results on the same questions: "
         "gains are optimistic; not a pre-registered test.** Baselines are study 5 Part A's rows. 95% paired cluster bootstrap by novel "
         f"(seed {SEED}). {S['n']} questions on {S['novels']} novels.", "",
         "| Method | 2000 words | 4000 words | 8000 words | Pooled | Clue recall |", "|---|---|---|---|---|---|"]
    for m in sorted(meth, key=lambda m: -S["accuracy"][m]["pooled"]):
        a = S["accuracy"][m]
        L.append(f"| {m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} | {S['clue_recall'][m]:.1f}% |")
    L += ["", "Differences in accuracy (points; pooled, then per budget) and in clue recall:", ""]
    for k, v in S["diff"].items():
        L.append(f"- **{k}:** pooled {f(v['pooled'])}; @2000 {f(v['2000'])}; @4000 {f(v['4000'])}; @8000 {f(v['8000'])}; "
                 f"clue recall {f(S['clue_diff'][k])}")
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return S


# ------------------------------------------------------------------------------------------------- gold-evidence oracle
ORACLE_OUT = "results/explore_oracle"
ORACLE = ("gold_clues", "gold_fill", "gold_answer")


def para_sents(x, paras):
    """Sentence indices of the given paragraphs, in document order."""
    want = set(paras)
    return [i for i, p in enumerate(x["para_of"]) if p in want]


def take_paras(x, paras, B, have=None):
    """Whole paragraphs in the order given, skipping one that does not fit the remaining budget; returns sentence indices."""
    keep, used = set(have or ()), sum(len(x["sents"][i].split()) for i in (have or ()))
    for p in paras:
        ss = [i for i in para_sents(x, [p]) if i not in keep]
        n = sum(len(x["sents"][i].split()) for i in ss)
        if ss and used + n <= B:
            keep |= set(ss)
            used += n
    return keep


def oracle_sel(x, rr, B):
    """gold_clues: the annotated clue paragraphs only (natural length, at most B words).
    gold_fill: the clue paragraphs, then the reranker's best 100-word passages (explore_rr scores) until B words: matched budget.
    gold_answer: the clue paragraphs and the answer paragraph (may state the answer outright: reported separately)."""
    from .mabsp_study4 import words_of
    clues = take_paras(x, x["clues"], B)
    ps = chunks(x["sents"], PASSAGE_WORDS)
    fill, used = set(clues), sum(len(x["sents"][i].split()) for i in clues)
    for k in sorted(range(len(ps)), key=lambda k: (-rr[k], k)):
        ss = [i for i in ps[k] if i not in fill]
        n = sum(len(x["sents"][i].split()) for i in ss)
        if ss and used + n <= B:
            fill |= set(ss)
            used += n
    ans = take_paras(x, [x["answer_para"]], B, clues) if x["answer_para"] is not None else clues
    return {"gold_clues": words_of(x["sents"], clues), "gold_fill": words_of(x["sents"], fill), "gold_answer": words_of(x["sents"], ans)}


def oracle_item(st, x, rr):
    from .mabsp_study5 import clue_cover
    gw = sum(len(x["sents"][i].split()) for i in para_sents(x, x["clues"]))
    row = {"id": x["id"], "cluster": x["cluster"], "source": x["source"], "y": x["y"], "clues": len(x["clues"]), "clue_words": gw,
           "answer_in_clues": x["answer_para"] in x["clues"], "methods": {}}
    for B in BUDGETS4:
        for name, kept in oracle_sel(x, rr, B).items():
            st._record(row, x, name, B, kept)
    return row


def run_oracle(a, st=None, items=None, rr=None, out=None):
    out = pathlib.Path(out or (ORACLE_OUT + "_debug" if a.debug else ORACLE_OUT))
    out.mkdir(parents=True, exist_ok=True)
    if items is not None:
        pass
    elif a.debug:
        items = debug_items(2)
        rr = {x["id"]: list(np.random.default_rng(SEED).random(len(chunks(x["sents"], PASSAGE_WORDS)))) for x in items}
    else:
        items = build_items(fetch_dqa())[0]
        rr = {r["id"]: r["rr"] for r in map(json.loads, open(pathlib.Path(OUT) / "main.jsonl"))}
        items = [x for x in items if x["id"] in rr]
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "debug": a.debug, "items": len(items),
                   "decider": DECIDER, "methods": ORACLE, "budgets": BUDGETS4,
                   "note": "exploratory gold-evidence oracle; designed after study 5 results"}, open(meta, "w"), indent=1)
    st = st or Study5(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), None, None, None)
    append_rows(out / "main.jsonl", items, lambda x: oracle_item(st, x, rr[x["id"]]), "oracle")
    m = json.load(open(meta))
    m["end"], m["rows"] = time.strftime("%Y-%m-%d %H:%M:%S"), sum(1 for _ in open(out / "main.jsonl"))
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def oracle_report(root=ORACLE_OUT, s5=S5, rr_root=OUT):
    root = pathlib.Path(root)
    O = {r["id"]: r for r in map(json.loads, open(root / "main.jsonl"))}
    A = {r["id"]: r for r in map(json.loads, open(pathlib.Path(s5) / "main_a.jsonl"))}
    E = {r["id"]: r for r in map(json.loads, open(pathlib.Path(rr_root) / "main.jsonl"))} if (pathlib.Path(rr_root) / "main.jsonl").exists() else {}
    ids = [i for i in A if i in O]
    cl = [A[i]["cluster"] for i in ids]
    src = {**{m: O for m in ORACLE}, **{m: A for m in ("market", "bids_only", "dense_rerank", "bm25", "trunc_middle")}}
    if E and all(i in E for i in ids):
        src["market_rr"] = E

    def acc(m, B=None):
        return [np.mean([src[m][i]["methods"][f"{m}@{b}"]["pred"] == A[i]["y"] for b in ([B] if B else BUDGETS4)]) for i in ids]
    none = [A[i]["methods"]["none"]["pred"] == A[i]["y"] for i in ids]
    S = {"n": len(ids), "novels": len(set(cl)), "question_only": 100 * float(np.mean(none)), "accuracy": {}, "diff": {},
         "clue_words_median": float(np.median([O[i]["clue_words"] for i in ids])),
         "answer_in_clues": int(sum(O[i]["answer_in_clues"] for i in ids)),
         "gold_clues_complete": {str(B): 100 * float(np.mean([O[i]["methods"][f"gold_clues@{B}"]["clues_kept"] == O[i]["clues"] for i in ids]))
                                 for B in BUDGETS4}}
    for m in src:
        S["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
    pairs = [("gold_clues", "dense_rerank"), ("gold_fill", "dense_rerank"), ("gold_fill", "market"), ("gold_clues", "market"),
             ("gold_answer", "gold_clues"), ("gold_fill", "gold_clues")]
    for p, q in pairs:
        S["diff"][f"{p} - {q}"] = {"pooled": [100 * v for v in boot_diff(acc(p), acc(q), cl)],
                                   **{str(B): [100 * v for v in boot_diff(acc(p, B), acc(q, B), cl)] for B in BUDGETS4}}
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    L = ["# Exploratory: gold-evidence oracle (DetectiveQA)", "",
         "Generated by `explore_rr.py` from the raw rows. **Exploratory (designed after study 5's results); uses the gold annotations, so the "
         "oracle conditions are diagnostic upper bounds, not methods.** Same decider, prompts and budgets as study 5 Part A; other rows from study 5 "
         f"(and `explore_rr`). 95% paired cluster bootstrap by novel (seed {SEED}). {S['n']} questions on {S['novels']} novels.", "",
         "- `gold_clues`: the annotated clue paragraphs only (natural length, at most the budget); `gold_fill`: the clue paragraphs, then the "
         "reranker's best passages up to the budget (matched length); `gold_answer`: clues plus the answer paragraph (may state the answer: "
         "reported separately).",
         f"- Median length of all clue paragraphs: {S['clue_words_median']:.0f} words; answer paragraph is itself a clue in {S['answer_in_clues']} "
         f"questions; all clues fit the budget in {S['gold_clues_complete']['2000']:.1f}% / {S['gold_clues_complete']['4000']:.1f}% / "
         f"{S['gold_clues_complete']['8000']:.1f}% of questions (2000 / 4000 / 8000 words). Question only: {S['question_only']:.1f}%.", "",
         "| Condition | 2000 words | 4000 words | 8000 words | Pooled |", "|---|---|---|---|---|"]
    for m in sorted(src, key=lambda m: -S["accuracy"][m]["pooled"]):
        a = S["accuracy"][m]
        L.append(f"| {m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} |")
    L += ["", "Differences in accuracy (points; pooled, then per budget):", ""]
    for k, v in S["diff"].items():
        L.append(f"- **{k}:** pooled {f(v['pooled'])}; @2000 {f(v['2000'])}; @4000 {f(v['4000'])}; @8000 {f(v['8000'])}")
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report", "oracle", "oracle_report"])
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    {"run": run, "report": lambda a: report(), "oracle": run_oracle, "oracle_report": lambda a: oracle_report()}[a.step](a)


if __name__ == "__main__":
    main()
