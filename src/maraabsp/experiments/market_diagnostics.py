"""POST-HOC DIAGNOSTICS (not pre-registered; no hypothesis is tested; no model is run). Two properties of the implemented sentence
market on the two novel benchmarks, extending `market_gap.py` (QuALITY):

  1. Unselectable sentences: a sentence longer than its chunk's capacity K_c = 0.5 x (words in the chunk) can never be bought, whatever
     its bid or relevance. Reported as a share of sentences and of words, per benchmark, and (DetectiveQA) for gold clue paragraphs.
     Also the Proposition 2 quantities s = longest sentence and kappa = min(B, min_c K_c), and how often s < kappa (bound non-vacuous).
  2. Optimality gap: value of the whole-sentence market / optimum of its LP relaxation (fractional greedy, Proposition 1), per
     question and budget, with the stored 3B bids (study 4: rounded to 4 decimals; study 5 Part A: 6 decimals) and BM25 relevance
     recomputed exactly as the market did. LP* >= OPT, so the ratio is a lower bound on value / OPT.

  python -m maraabsp.experiments.market_diagnostics --inf PATH_TO_longbook_choice_eng.jsonl --dqa-cache DIR
      -> results/market_diagnostics/summary.json, REPORT.md
Data are the registered public files (InfiniteBench SHA-256 checked; DetectiveQA files checked against the manifest)."""
import argparse
import json
import pathlib

import numpy as np

from .feasibility_quality import chunks
from .market_gap import lp_value
from .mabsp_study import MAX_SHARE, bm25_scores
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4

OUT = pathlib.Path("results/market_diagnostics")


def structure(sents, cap=MAX_SHARE):
    """Per document: which sentences can never be selected (w_i > K_c), and the Proposition 2 quantities."""
    cs = chunks(sents)
    w = [len(s.split()) for s in sents]
    K = [cap * sum(w[i] for i in c) for c in cs]
    bad = [i for ci, c in enumerate(cs) for i in c if w[i] > K[ci]]
    full = [K[ci] for ci, c in enumerate(cs) if ci < len(cs) - 1] or K       # every chunk but the last (often short)
    return {"cs": cs, "w": w, "bad": set(bad), "s": max(w), "kmin": min(K), "kmin_full": min(full),
            "n_sent": len(sents), "n_words": sum(w), "bad_words": sum(w[i] for i in bad)}


def gap(sents, cs, bids, rel, B):
    keep, _ = sentence_market(sents, cs, bids, rel, B)
    d = {i: bids[ci] * rel[i] for ci, c in enumerate(cs) for i in c}
    sel = {i for (i, _j) in keep}
    g = sum(d[i] * len(sents[i].split()) for i in sel)
    lp = lp_value(sents, cs, bids, rel, B)
    return g / lp if lp > 0 else 1.0, sum(len(sents[i].split()) for i in sel)


def analyse(items, bids, clue_paras=False):
    """items: dicts with id, cluster, sents, qtext (and para_of, clues for DetectiveQA). bids: {id: stored bids}."""
    docs, ratios, fill, clue_tot, clue_bad = {}, {B: [] for B in BUDGETS4}, {B: [] for B in BUDGETS4}, 0, 0
    for x in items:
        if x["id"] not in bids:
            continue
        key = x["cluster"]
        if key not in docs:
            docs[key] = structure(x["sents"])
        st = docs[key]
        if len(bids[x["id"]]) != len(st["cs"]):
            raise ValueError(f"{x['id']}: stored bids do not match the chunks")
        if clue_paras:
            cs_ = [i for i, p in enumerate(x["para_of"]) if p in set(x["clues"])]
            clue_tot += len(cs_)
            clue_bad += sum(i in st["bad"] for i in cs_)
        rel = bm25_scores(x["sents"], x["qtext"])
        for B in BUDGETS4:
            r, used = gap(x["sents"], st["cs"], bids[x["id"]], rel, B)
            ratios[B].append(r)
            fill[B].append(used / B)
    D = list(docs.values())
    allr = np.concatenate([np.array(v) for v in ratios.values()])
    kap = lambda st, B, k: min(B, st[k])
    S = {"questions": len(ratios[BUDGETS4[0]]), "documents": len(D),
         "unselectable": {"sentences": sum(len(st["bad"]) for st in D), "of_sentences": sum(st["n_sent"] for st in D),
                          "share_sentences": sum(len(st["bad"]) for st in D) / sum(st["n_sent"] for st in D),
                          "share_words": sum(st["bad_words"] for st in D) / sum(st["n_words"] for st in D),
                          "documents_with_any": sum(bool(st["bad"]) for st in D)},
         "prop2": {"longest_sentence_median": float(np.median([st["s"] for st in D])),
                   "kmin_median": float(np.median([st["kmin"] for st in D])),
                   "kmin_full_chunks_median": float(np.median([st["kmin_full"] for st in D])),
                   "share_docs_bound_nonvacuous": {str(B): float(np.mean([st["s"] < kap(st, B, "kmin") for st in D])) for B in BUDGETS4},
                   "share_docs_bound_nonvacuous_full_chunks": {str(B): float(np.mean([st["s"] < kap(st, B, "kmin_full") for st in D]))
                                                               for B in BUDGETS4},
                   "median_bound_full_chunks": {str(B): float(np.median([max(0.0, 1 - st["s"] / kap(st, B, "kmin_full")) for st in D]))
                                                for B in BUDGETS4}},
         "gap": {"mean_ratio": float(allr.mean()), "min_ratio": float(allr.min()), "p05_ratio": float(np.percentile(allr, 5)),
                 "share_at_least_99": float(np.mean(allr >= 0.99)),
                 "by_budget": {str(B): {"mean": float(np.mean(v)), "min": float(np.min(v)), "p05": float(np.percentile(v, 5)),
                                        "mean_budget_used": float(np.mean(fill[B]))} for B, v in ratios.items()}}}
    if clue_paras:
        S["unselectable"]["clue_sentences"] = clue_bad
        S["unselectable"]["of_clue_sentences"] = clue_tot
        S["unselectable"]["share_clue_sentences"] = clue_bad / clue_tot if clue_tot else 0.0
    return S


def report(S):
    L = ["# Post-hoc diagnostics of the sentence market on the novel benchmarks", "",
         "Generated by `market_diagnostics.py`. **Post-hoc and descriptive: no hypothesis is tested and no model is run.** Stored 3B bids, "
         "BM25 relevance recomputed as in the market, cap 0.5, budgets 2,000 / 4,000 / 8,000 words. Ratio = market value / LP optimum "
         "(fractional greedy, Proposition 1); LP >= OPT, so the ratio is a lower bound on value / OPT.", ""]
    for name, s in S.items():
        u, p, g = s["unselectable"], s["prop2"], s["gap"]
        L += [f"## {name}: {s['questions']} questions, {s['documents']} novels", "",
              f"- **Unselectable sentences** (longer than half their chunk): {u['sentences']:,} of {u['of_sentences']:,} "
              f"({100 * u['share_sentences']:.2f}% of sentences, {100 * u['share_words']:.2f}% of words); novels with any: {u['documents_with_any']} of {s['documents']}."]
        if "clue_sentences" in u:
            L.append(f"- Of gold clue sentences: {u['clue_sentences']:,} of {u['of_clue_sentences']:,} unselectable ({100 * u['share_clue_sentences']:.2f}%).")
        L += [f"- **Proposition 2:** median longest sentence s = {p['longest_sentence_median']:.0f} words; median min_c K_c = {p['kmin_median']:.0f} "
              f"(all chunks) and {p['kmin_full_chunks_median']:.0f} (excluding each novel's last chunk). Share of novels with s < kappa (bound "
              "non-vacuous), all chunks: " + ", ".join(f"{k}: {100 * v:.0f}%" for k, v in p["share_docs_bound_nonvacuous"].items()) +
              "; excluding the last chunk: " + ", ".join(f"{k}: {100 * v:.0f}%" for k, v in p["share_docs_bound_nonvacuous_full_chunks"].items()) +
              ". Median bound 1 - s/kappa (excluding the last chunk): " + ", ".join(f"{k}: {v:.2f}" for k, v in p["median_bound_full_chunks"].items()) + ".",
              f"- **Optimality gap:** mean ratio {100 * g['mean_ratio']:.2f}% (5th percentile {100 * g['p05_ratio']:.2f}%, minimum {100 * g['min_ratio']:.2f}%); "
              f"{100 * g['share_at_least_99']:.1f}% of question-budget pairs at >= 99%.", "",
              "| Budget | Mean ratio | 5th percentile | Minimum | Budget used |", "|---|---|---|---|---|"]
        for B, v in g["by_budget"].items():
            L.append(f"| {B} | {100 * v['mean']:.2f}% | {100 * v['p05']:.2f}% | {100 * v['min']:.2f}% | {100 * v['mean_budget_used']:.1f}% |")
        L.append("")
    L += ["Limitations: the ratio is against the LP relaxation of the market's own objective (sum of bid x BM25 x words), not against "
          "decision accuracy; study 4 bids are stored rounded to 4 decimals (the re-run market matches study 4's decisions in 96.4% of cases); "
          "the unselectable count depends on the sentence splitter (studies 4-5 split segments longer than 400 words into 400-word pieces)."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inf", required=True, help="local copy of InfiniteBench longbook_choice_eng.jsonl (SHA-256 checked)")
    ap.add_argument("--dqa-cache", required=True, help="folder for the DetectiveQA files (downloaded if missing, SHA-256 checked)")
    a = ap.parse_args()
    from . import mabsp_study4 as m4
    from . import mabsp_study5 as m5
    S = {}
    inf = m4.to_items(m4.fetch_infbench(a.inf))[0]
    b4 = {r["id"]: r["bids"] for r in map(json.loads, open(m4.OUT + "/main.jsonl"))}
    S["InfiniteBench (study 4)"] = analyse(inf, b4)
    del inf
    dqa = m5.build_items(m5.fetch_dqa(a.dqa_cache))[0]
    b5 = {r["id"]: r["bids"] for r in map(json.loads, open(m5.OUT + "/main_a.jsonl"))}
    S["DetectiveQA (study 5 Part A)"] = analyse(dqa, b5, clue_paras=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"note": "post-hoc diagnostics; not pre-registered; no model run", **S}, open(OUT / "summary.json", "w"), indent=1)
    (OUT / "REPORT.md").write_text(report(S))
    print(report(S))


if __name__ == "__main__":
    main()
