"""MA-ABSP study 2 (plans/MA_ABSP_STUDY2.md): the market trades whole sentences. Writes raw rows only.

  python -m maraabsp.experiments.mabsp_study2 run [--limit N]      (--limit: debugging; writes to results/mabsp_study2_debug)
Rows are appended per item to results/mabsp_study2/{policy,quality}.jsonl; a restart skips finished items."""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np

from ..compression import evidence as ev
from ..decision.model import DecisionModel
from .common import load_data
from .feasibility_auction2 import clear
from .feasibility_quality import chunks, fetch, flat_index, keep_words, questions
from .mabsp_study import (AGENT, BUDGETS, DECIDER, DEVICE, LABELS3, MAX_SHARE, POLICY_OPTIONS, POLICY_Q, GpuABSP, Study, bm25_scores,
                          git_rev, top_sentences, top_words)

OUT = "results/mabsp_study2"
POLICY2_SHA = "6b6523a1769991d5ac4f3d3af08023cec753d89650b85831bb9ba3c56244e487"   # plans/MA_ABSP_STUDY2.md


def sentence_market(sents, cs, bids, rel, B, cap=MAX_SHARE, normalise=False):
    """Sentence-unit market. Chunk agent c values sentence s at d_s = b_c * r_s per word (r_s: the relevance score, optionally
    normalised to mean 1 within the chunk). At a price lambda per word, c offers every sentence with d_s >= lambda, at most
    cap * |c| words. The auctioneer lowers lambda until the budget B is filled: sentences are bought in decreasing d_s, and a
    sentence that does not fit the remaining budget or its chunk's cap is skipped (greedy knapsack)."""
    dens = {}
    for ci, c in enumerate(cs):
        r = np.array([rel[i] for i in c], float)
        if normalise:
            r = r / r.mean() if r.mean() > 0 else np.ones_like(r)
        for i, v in zip(c, r):
            dens[i] = (bids[ci] * float(v), ci)
    capw = {ci: cap * sum(len(sents[i].split()) for i in c) for ci, c in enumerate(cs)}
    used, per, keep, price = 0, {}, set(), None
    for i in sorted(dens, key=lambda i: (-dens[i][0], i)):
        n, ci = len(sents[i].split()), dens[i][1]
        if used + n <= B and per.get(ci, 0) + n <= capw[ci]:
            keep |= {(i, j) for j in range(n)}
            used += n
            per[ci] = per.get(ci, 0) + n
            price = dens[i][0]
    return keep, price


def sentence_means(sents, word_scores):
    out, k = [], 0
    for s in sents:
        n = len(s.split())
        out.append(float(np.mean(word_scores[k:k + n])) if n else 0.0)
        k += n
    return out


class Study2(Study):
    def __init__(self, decider, agent, absp):
        self.d, self.agents, self.absp = decider, {"3b": agent}, absp

    def item(self, x):
        words = [w for s in x["sents"] for w in s.split()]
        n = len(words)
        sc_absp, _ = self.absp.plain(words)
        sc_q, _ = self.absp.question(words, x["qtext"])
        bm = bm25_scores(x["sents"], x["qtext"])
        qs_sent = sentence_means(x["sents"], sc_q)
        cs = chunks(x["sents"])
        bids, btok = self.bids(x, cs, self.agents["3b"])
        row = {"id": x["id"], "cluster": x["cluster"], "domain": x["domain"], "y": x["y"], "words": n, "chunks": len(cs),
               "bid_tokens": btok, "bids": [round(b, 4) for b in bids], "methods": {}}
        pred, lp, t = self.decide(x, x["full"])
        row["methods"]["full"] = {"pred": pred, "logp": lp, "decider_tokens": t}
        for r in BUDGETS:
            B = ev.n_keep(n, r)
            vals, caps = self.values(x, cs, bids, sc_q)
            sel = {"absp": top_words(x["idx"], sc_absp, B),
                   "bm25": top_sentences(x["sents"], bm, B),
                   "question_absp_sent": top_sentences(x["sents"], qs_sent, B),
                   "market_word": clear(vals, caps, B, set())[0],
                   "market_sent_bm25": sentence_market(x["sents"], cs, bids, bm, B)[0],
                   "market_sent_qabsp": sentence_market(x["sents"], cs, bids, qs_sent, B, normalise=True)[0]}
            for name, kept in sel.items():
                pred, lp, t = self.decide(x, keep_words(x["sents"], kept))
                m = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
                if x["critical"]:
                    m["critical_kept"] = [sum((i, j) in kept for j in range(len(x["sents"][i].split()))) / max(1, len(x["sents"][i].split()))
                                          for i in x["critical"]]
                row["methods"][f"{name}@{r}"] = m
        return row


def policy_items(limit=None):
    if limit is None and hashlib.sha256(pathlib.Path("data/mab_policy2.jsonl").read_bytes()).hexdigest() != POLICY2_SHA:
        raise RuntimeError("data/mab_policy2.jsonl does not match the pre-registered SHA-256")
    out = []
    for x in load_data("mab_policy2" if limit is None else "mab_policy")[:limit]:    # debug runs use the final study's (used) policies
        sents = [s["text"] for s in x["spans"]]
        q = POLICY_Q.format(query=x["query"])
        out.append({"id": x["id"], "cluster": x.get("pair_id") or x["id"], "domain": "policy", "sents": sents, "idx": flat_index(sents),
                    "full": " ".join(sents), "query": x["query"], "question": q, "options": POLICY_OPTIONS,
                    "qtext": q + " " + " ".join(POLICY_OPTIONS), "y": "ADI".index(x["label"]), "critical": list(x["gold_critical"])})
    return out


def quality_items(limit=None):
    if limit is None:
        dev = fetch("dev")
        used = {a["article_id"] for a in dev[:84]}            # articles of the screens and the final study
        qs = questions([a for a in dev[84:] if a["article_id"] not in used], 10 ** 6)
    else:
        qs = questions(fetch("train"), limit)[:limit]
    return [{"id": q["id"], "cluster": q["article"], "domain": "quality", "sents": q["sents"], "idx": flat_index(q["sents"]),
             "full": " ".join(q["sents"]), "question": q["question"], "options": q["options"],
             "qtext": q["question"] + " " + " ".join(q["options"]), "y": q["y"], "critical": []} for q in qs]


def run(a, study=None):
    out = pathlib.Path(OUT + "_debug" if a.limit is not None else OUT)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "limit": a.limit,
                   "models": {"decider": DECIDER, "agent": AGENT}, "budgets": BUDGETS}, open(meta, "w"), indent=1)
    st = study or Study2(DecisionModel(DECIDER, LABELS3, max_input_tokens=12000), DecisionModel(AGENT, LABELS3, max_input_tokens=12000), GpuABSP())
    plan = [("quality", quality_items(a.limit)), ("policy", policy_items(a.limit))]
    for name, xs in plan:
        path = out / f"{name}.jsonl"
        done = {json.loads(s)["id"] for s in open(path)} if path.exists() else set()
        for k, x in enumerate(xs):
            if x["id"] in done:
                continue
            row = st.item(x)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            if k % 20 == 0:
                print(f"{time.strftime('%H:%M:%S')} {name} {k + 1}/{len(xs)}", flush=True)
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["counts"] = {name: sum(1 for _ in open(out / f"{name}.jsonl")) for name, _ in plan}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--limit", type=int)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
