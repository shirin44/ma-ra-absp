"""Feasibility check 4 (plans/FEASIBILITY_QUALITY.md): multi-agent ABSP on QuALITY. Exploratory screening, not evidence.

  python -m maraabsp.experiments.feasibility_quality all [--limit N]   (--limit: debugging on the train sanity questions only)"""
import argparse
import hashlib
import json
import math
import pathlib
import re
import urllib.request
from collections import Counter

import numpy as np
import torch

from ..compression import evidence as ev
from ..compression.absp import ABSP, chunk_bounds
from ..decision.model import DecisionModel

OUT = pathlib.Path("results/feasibility_quality")
BASE = "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped."
SHA = {"dev": "99852d874994078e4b4112b71ceca4dd35aa3a24ff6d3a35c051be25295b4fef",
       "train": "4011e9952d5395beb8ff7637b963481a400630c1bbe2f40dc0d83f5d59f926ed"}
DECIDER, AGENT = "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
LETTERS = ("A", "B", "C", "D")
RATIO, CHUNK_WORDS, MAX_SHARE, MAX_IDS = 0.2, 400, 0.5, 5
LABELS3 = ["PERMITTED", "FORBIDDEN", "UNKNOWN"]

ANSWER_SYSTEM = "You answer a multiple-choice question about a text. Answer with one letter."
ANSWER = """Text{note}:
{text}

Question: {question}
A) {o0}
B) {o1}
C) {o2}
D) {o3}

Answer with one letter: A, B, C or D."""
BID = """Passage:
{chunk}

Question: {question}
Options: {options}

Does this passage contain information that helps answer the question? Answer with one word: YES or NO."""
PICK_SYSTEM = "You choose sentences that are needed to answer a question. Reply with sentence numbers only."
PICK = """Question: {question}
Options: {options}

Sentences already chosen from earlier parts of the text:
{chosen}

Numbered sentences from the next part of the text:
{sentences}

List the numbers of at most 5 sentences from this part that are needed to answer the question, separated by commas, or NONE."""


def fetch(split):
    raw = urllib.request.urlopen(BASE + split, timeout=180).read()
    if hashlib.sha256(raw).hexdigest() != SHA[split]:
        raise RuntimeError(f"QuALITY {split} does not match the recorded SHA-256")
    return [json.loads(line) for line in raw.decode().split("\n") if line.strip()]   # not splitlines(): articles contain U+2028


def sentences(text):
    parts = re.split(r"(?<=[.!?\"”])\s+(?=[A-Z\"“(])", re.sub(r"\s+", " ", text).strip())
    return [p for p in parts if p.strip()]


def questions(articles, need, per_article=None):
    out = []
    for a in articles:
        sents = sentences(a["article"])
        for q in a["questions"][:per_article]:
            out.append({"id": q["question_unique_id"], "article": a["article_id"], "sents": sents, "question": q["question"],
                        "options": q["options"], "y": q["gold_label"] - 1})
        if len(out) >= need:
            break
    return out


def chunks(sents, words=CHUNK_WORDS):
    out, size = [], 0
    for i, s in enumerate(sents):
        n = len(s.split())
        if not out or size + n > words:
            out.append([])
            size = 0
        out[-1].append(i)
        size += n
    return out


def budget(x):
    return ev.n_keep(sum(len(s.split()) for s in x["sents"]), RATIO)


def qtext(x):
    return x["question"] + " " + " ".join(x["options"])


class QABSP(ABSP):
    """Question-aware ABSP: each word's score is the mean attention it receives from the question and options, appended after its window."""

    def qscores(self, words, query):
        key = (tuple(words), query)
        if key not in self._cache:
            self._cache[key] = self._qscores(words, query)
        return self._cache[key]

    def _qscores(self, words, query):
        q = self.tok.encode(" " + query, add_special_tokens=False)[-200:]
        ids, spans = [], []
        for w in words:
            t = self.tok.encode(" " + w, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t)))
            ids += t
        tok = np.zeros(len(ids))
        for a, b in chunk_bounds(spans, len(ids), self.window - len(q), True):
            inp = ids[a:b] + q
            with torch.no_grad():
                att = self.model(input_ids=torch.tensor([inp]), output_attentions=True).attentions
            A = torch.stack(att).squeeze(1).mean((0, 1)).float().numpy()
            tok[a:b] = A[b - a:, :b - a].mean(0)
        return np.array([tok[a:b].mean() for a, b in spans]), len(ids) + len(q) * math.ceil(len(ids) / max(1, self.window - len(q)))


def keep_words(sents, kept):
    """kept: set of (sentence index, word index). Renders kept words in source order."""
    return " ".join(w for i, s in enumerate(sents) for j, w in enumerate(s.split()) if (i, j) in kept)


def flat_index(sents):
    return [(i, j) for i, s in enumerate(sents) for j, _ in enumerate(s.split())]


class Methods:
    def __init__(self, decider, agent, absp, qabsp):
        self.d, self.a, self.absp, self.q = decider, agent, absp, qabsp

    def answer(self, x, text, note=""):
        o = x["options"]
        s = self.d.choose(self.d.chat(ANSWER_SYSTEM, ANSWER.format(note=note, text=text, question=x["question"], o0=o[0], o1=o[1], o2=o[2], o3=o[3])),
                          LETTERS)
        return int(np.argmax(s["logp"])), s["logp"], s["tokens"]

    def full(self, x):
        return " ".join(x["sents"]), {}

    def absp_plain(self, x):
        inst = {"spans": [{"text": s} for s in x["sents"]]}
        masks, n = self.absp.compress(inst, RATIO)
        return ev.render(inst, masks), {"proxy_tokens": n}

    def absp_question(self, x):
        idx = flat_index(x["sents"])
        sc, n = self.q.qscores([w for s in x["sents"] for w in s.split()], qtext(x))
        top = set(np.argsort(sc)[-budget(x):].tolist())
        return keep_words(x["sents"], {idx[k] for k in top}), {"proxy_tokens": n}

    def auction(self, x):
        idx, B = flat_index(x["sents"]), budget(x)
        sc, n = self.q.qscores([w for s in x["sents"] for w in s.split()], qtext(x))
        pos = {p: k for k, p in enumerate(idx)}
        bids, agent_tokens = [], 0
        for c in chunks(x["sents"]):
            r = self.a.choose(self.a.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][i] for i in c), question=x["question"],
                                                                           options=" | ".join(x["options"]))), ("YES", "NO"))
            agent_tokens += r["tokens"]
            bids.append((float(np.exp(r["logp"][0]) / np.exp(r["logp"]).sum()), c))
        kept, left = set(), B
        for bid, c in sorted(bids, key=lambda t: -t[0]):
            if left <= 0:
                break
            words = [(i, j) for i in c for j, _ in enumerate(x["sents"][i].split())]
            take = min(left, int(MAX_SHARE * len(words)))
            best = sorted(words, key=lambda p: -sc[pos[p]])[:take]
            kept |= set(best)
            left -= len(best)
        return keep_words(x["sents"], kept), {"proxy_tokens": n, "agent_tokens": agent_tokens, "bids": [round(b, 3) for b, _ in bids]}

    def extractive_chain(self, x):
        B, chosen, used, agent_tokens = budget(x), [], 0, 0
        for c in chunks(x["sents"]):
            if used >= B:
                break
            prev = "\n".join(x["sents"][i] for i in chosen) or "None"
            numbered = "\n".join(f"[{k}] {x['sents'][i]}" for k, i in enumerate(c))
            g = self.a.generate(self.a.chat(PICK_SYSTEM, PICK.format(question=x["question"], options=" | ".join(x["options"]), chosen=prev,
                                                                    sentences=numbered)), 24)
            agent_tokens += g["tokens_in"] + g["tokens_out"]
            for k in dict.fromkeys(int(v) for v in re.findall(r"\d+", g["text"])):
                if k < len(c) and used + len(x["sents"][c[k]].split()) <= B and len([1 for i in chosen if i in c]) < MAX_IDS:
                    chosen.append(c[k])
                    used += len(x["sents"][c[k]].split())
        chosen = sorted(set(chosen))
        return " ".join(x["sents"][i] for i in chosen), {"agent_tokens": agent_tokens, "sentences": chosen}

    def bm25(self, x, k1=1.5, b=0.75):
        docs = [re.findall(r"[a-z0-9]+", s.lower()) for s in x["sents"]]
        q = re.findall(r"[a-z0-9]+", qtext(x).lower())
        N, avg = len(docs), np.mean([len(d) for d in docs]) or 1
        df = Counter(t for d in docs for t in set(d))
        sc = [sum((math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * d.count(t) * (k1 + 1)) / (d.count(t) + k1 * (1 - b + b * len(d) / avg))
                  for t in set(q) if t in df) for d in docs]
        B, used, keep = budget(x), 0, []
        for i in np.argsort(sc)[::-1]:
            n = len(x["sents"][i].split())
            if used + n <= B:
                keep.append(int(i))
                used += n
        return " ".join(x["sents"][i] for i in sorted(keep)), {}


NOTE = {"full": "", "absp_plain": " (shortened)", "absp_question": " (shortened)", "auction": " (shortened)",
        "extractive_chain": " (selected sentences)", "bm25": " (selected sentences)"}


def evaluate(m, xs):
    rows = []
    for x in xs:
        r = {"id": x["id"], "article": x["article"], "y": x["y"], "words": sum(len(s.split()) for s in x["sents"]), "budget": budget(x)}
        for name in NOTE:
            text, info = getattr(m, name)(x)
            pred, lp, toks = m.answer(x, text, NOTE[name])
            r[name] = {"pred": pred, "logp": lp, "decider_tokens": toks, "kept_words": len(text.split()),
                       **{k: v for k, v in info.items() if k != "sentences"}}
        rows.append(r)
    return rows


def summarize(rows):
    from sklearn.metrics import roc_auc_score
    S = {"questions": len(rows), "articles": len({r["article"] for r in rows})}
    for name in NOTE:
        S[name] = {"accuracy": float(np.mean([r[name]["pred"] == r["y"] for r in rows])),
                   "agrees with full": float(np.mean([r[name]["pred"] == r["full"]["pred"] for r in rows])),
                   "decider tokens": float(np.mean([r[name]["decider_tokens"] for r in rows])),
                   "kept words": float(np.mean([r[name]["kept_words"] for r in rows])),
                   "agent tokens": float(np.mean([r[name].get("agent_tokens", 0) for r in rows]))}
    best = max(("auction", "extractive_chain"), key=lambda k: S[k]["accuracy"])
    agree = np.array([r["auction"]["pred"] == r["extractive_chain"]["pred"] for r in rows], float)
    fid = np.array([r[best]["pred"] == r["full"]["pred"] for r in rows])
    auroc = float(roc_auc_score(fid, agree)) if 0 < fid.mean() < 1 and 0 < agree.mean() < 1 else None
    S["best multi-agent"] = best
    S["criteria"] = {"Q1": S[best]["accuracy"] >= S["absp_plain"]["accuracy"] + 0.10, "Q2": S[best]["accuracy"] >= S["bm25"]["accuracy"] - 0.02,
                     "Q3": auroc is not None and auroc >= 0.75}
    S["Q3 AUROC"] = auroc
    return S


def cmd_all(a):
    global OUT
    if a.limit is not None:
        OUT = pathlib.Path("results/feasibility_quality_debug")
        xs = questions(fetch("train"), a.limit)[:a.limit]
        parts = {"sanity": xs}
    else:
        parts = {"sanity": questions(fetch("train"), 10)[:10], "eval": questions(fetch("dev"), 160)}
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
