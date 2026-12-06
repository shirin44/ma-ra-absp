"""Feasibility check 6 (plans/FEASIBILITY_AUCTION2.md): one-round vs two-round budget auction on QuALITY. Exploratory screening.

  python -m maraabsp.experiments.feasibility_auction2 all [--limit N]   (--limit: debugging on train sanity questions only)"""
import argparse
import json
import pathlib

import numpy as np

from ..compression.absp import ABSP
from ..decision.model import DecisionModel
from .feasibility_quality import (AGENT, BID, DECIDER, LABELS3, LETTERS, NOTE, Methods, QABSP, budget, chunks, fetch, flat_index, keep_words,
                                  qtext, questions)

OUT = pathlib.Path("results/feasibility_auction2")
MAX_SHARE = 0.5
REBID = """Passage:
{chunk}

Question: {question}
The two most likely answers so far are:
{x}) {ox}
{y}) {oy}
{evidence_block}
Does this passage contain information{novel} that helps decide between answer {x} and answer {y}? Answer with one word: YES or NO."""
EVIDENCE_BLOCK = """
Evidence that other readers have already supplied:
{evidence}
"""


def p_yes(r):
    return float(np.exp(r["logp"][0]) / np.exp(r["logp"]).sum())


def clear(values, caps, budget_words, taken):
    """Market clearing: one price lambda; each chunk supplies its words with value >= lambda, at most `caps[c]` new words.
    values: {(chunk, word position): value}. Returns the set of words bought and the clearing price."""
    by_chunk = {}
    for (c, p), v in values.items():
        if p not in taken:
            by_chunk.setdefault(c, []).append((v, p))
    offers = []
    for c, items in by_chunk.items():
        items.sort(reverse=True)
        offers += items[:caps[c]]
    offers.sort(reverse=True)
    bought = offers[:budget_words]
    price = bought[-1][0] if bought else None
    return {p for _, p in bought}, price


class Auction:
    def __init__(self, m):
        self.m = m

    def bids1(self, x, cs):
        out = []
        for c in cs:
            r = self.m.a.choose(self.m.a.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][i] for i in c), question=x["question"],
                                                                               options=" | ".join(x["options"]))), ("YES", "NO"))
            out.append((p_yes(r), r["tokens"]))
        return out

    def values(self, x, cs, bids):
        idx = flat_index(x["sents"])
        sc, _ = self.m.q.qscores([w for s in x["sents"] for w in s.split()], qtext(x))
        pos = {p: k for k, p in enumerate(idx)}
        vals, caps = {}, {}
        for ci, c in enumerate(cs):
            words = [(i, j) for i in c for j, _ in enumerate(x["sents"][i].split())]
            s = np.array([sc[pos[p]] for p in words])
            s = s / s.mean() if s.mean() > 0 else np.ones_like(s)
            for p, v in zip(words, s):
                vals[(ci, p)] = bids[ci] * v
            caps[ci] = int(MAX_SHARE * len(words))
        return vals, caps

    def one_round(self, x):
        cs = chunks(x["sents"])
        b = self.bids1(x, cs)
        vals, caps = self.values(x, cs, [v for v, _ in b])
        kept, price = clear(vals, caps, budget(x), set())
        return keep_words(x["sents"], kept), {"agent_tokens": sum(t for _, t in b), "price": price}

    def two_round(self, x, share_evidence=True):
        cs, B = chunks(x["sents"]), budget(x)
        b = self.bids1(x, cs)
        vals, caps = self.values(x, cs, [v for v, _ in b])
        kept1, p1 = clear(vals, caps, B // 2, set())
        text1 = keep_words(x["sents"], kept1)
        _, lp, dtok = self.m.answer(x, text1, " (shortened)")
        top = list(np.argsort(lp)[::-1][:2])
        X, Y = LETTERS[top[0]], LETTERS[top[1]]
        used = {ci: sum(1 for (cj, p) in vals if cj == ci and p in kept1) for ci in range(len(cs))}
        bids2, toks = [], sum(t for _, t in b)
        for ci, c in enumerate(cs):
            block = EVIDENCE_BLOCK.format(evidence=" ".join(text1.split()[:600])) if share_evidence else ""
            r = self.m.a.choose(self.m.a.chat("Answer with one word.", REBID.format(
                chunk=" ".join(x["sents"][i] for i in c), question=x["question"], x=X, ox=x["options"][top[0]], y=Y, oy=x["options"][top[1]],
                evidence_block=block, novel=", not already in that evidence," if share_evidence else "")), ("YES", "NO"))
            bids2.append(p_yes(r))
            toks += r["tokens"]
        vals2, caps2 = self.values(x, cs, bids2)
        caps2 = {ci: max(0, caps2[ci] - used[ci]) for ci in caps2}
        kept2, p2 = clear(vals2, caps2, B - len(kept1), kept1)
        return keep_words(x["sents"], kept1 | kept2), {"agent_tokens": toks, "round1_decider_tokens": dtok, "leading": [X, Y],
                                                       "price1": p1, "price2": p2, "bids2": [round(v, 3) for v in bids2]}


METHODS = ("full", "absp_plain", "bm25", "one_round", "two_round", "two_round_no_evidence")


def evaluate(m, xs):
    au, rows = Auction(m), []
    for x in xs:
        r = {"id": x["id"], "article": x["article"], "y": x["y"], "budget": budget(x)}
        for name in METHODS:
            if name in ("full", "absp_plain", "bm25"):
                text, info = getattr(m, name)(x)
            elif name == "one_round":
                text, info = au.one_round(x)
            else:
                text, info = au.two_round(x, share_evidence=name == "two_round")
            pred, lp, toks = m.answer(x, text, NOTE.get(name, " (shortened)"))
            r[name] = {"pred": pred, "logp": lp, "decider_tokens": toks, "kept_words": len(text.split()), **info}
        rows.append(r)
    return rows


def summarize(rows):
    S = {"questions": len(rows), "articles": len({r["article"] for r in rows})}
    acc = {m: np.array([r[m]["pred"] == r["y"] for r in rows], float) for m in METHODS}
    for m in METHODS:
        S[m] = {"accuracy": float(acc[m].mean()), "kept words": float(np.mean([r[m]["kept_words"] for r in rows])),
                "decider tokens": float(np.mean([r[m]["decider_tokens"] + r[m].get("round1_decider_tokens", 0) for r in rows])),
                "agent tokens": float(np.mean([r[m].get("agent_tokens", 0) for r in rows]))}
    arts = sorted({r["article"] for r in rows})
    idx = {a: [i for i, r in enumerate(rows) if r["article"] == a] for a in arts}
    rng = np.random.default_rng(0)
    samp = [np.concatenate([idx[a] for a in rng.choice(arts, len(arts))]) for _ in range(10000)]
    S["differences"] = {}
    for a, b in (("two_round", "one_round"), ("two_round", "two_round_no_evidence"), ("two_round", "absp_plain"), ("one_round", "absp_plain"),
                 ("two_round", "bm25"), ("full", "two_round")):
        d = acc[a] - acc[b]
        v = np.array([d[s].mean() for s in samp])
        S["differences"][f"{a} - {b}"] = [float(d.mean()), *np.percentile(v, [2.5, 97.5]).tolist()]
    S["criteria"] = {"M1": S["two_round"]["accuracy"] >= S["one_round"]["accuracy"] + 0.03,
                     "M2": S["two_round"]["accuracy"] >= S["absp_plain"]["accuracy"] + 0.10}
    return S


def cmd_all(a):
    global OUT
    if a.limit is not None:
        OUT = pathlib.Path("results/feasibility_auction2_debug")
        parts = {"sanity": questions(fetch("train"), a.limit)[:a.limit]}
    else:
        dev = fetch("dev")
        parts = {"sanity": questions(fetch("train"), 5)[:5], "eval": questions(dev[12:], 160)}
    OUT.mkdir(parents=True, exist_ok=True)
    m = a.methods or Methods(DecisionModel(DECIDER, LABELS3, max_input_tokens=12000), DecisionModel(AGENT, LABELS3, max_input_tokens=12000),
                             ABSP(), QABSP())
    S = {}
    for part, xs in parts.items():
        rows = evaluate(m, xs)
        (OUT / f"{part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        S[part] = summarize(rows)
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.methods = None
    cmd_all(a)


if __name__ == "__main__":
    main()
