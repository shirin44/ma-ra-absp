"""MA-ABSP final study (plans/MA_ABSP_STUDY.md). Writes raw rows only; the report is made later, after the rows are committed.

  python -m maraabsp.experiments.mabsp_study run [--limit N]      (--limit: debugging; writes to results/mabsp_study_debug)
Rows are appended per item to results/mabsp_study/{policy,quality,coa_policy,coa_quality}.jsonl; a restart skips finished items."""
import argparse
import json
import math
import pathlib
import re
import subprocess
import time
from collections import Counter

import numpy as np
import torch

from ..compression import evidence as ev
from ..compression.absp import ABSP, chunk_bounds, column_scores
from ..compression.baselines_long import LLMLingua2, chain_of_agents_mc
from ..decision.model import DecisionModel
from .common import load_data
from .feasibility_auction2 import EVIDENCE_BLOCK, REBID, clear, p_yes
from .feasibility_quality import ANSWER, ANSWER_SYSTEM, BID, LETTERS, chunks, fetch, flat_index, keep_words, questions

DECIDER, AGENT, SMALL = "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
LABELS3 = ["PERMITTED", "FORBIDDEN", "UNKNOWN"]
BUDGETS = (0.1, 0.2, 0.3)
MAX_SHARE = 0.5
POLICY_Q = "Is this request permitted under the policy? Request: {query}"
POLICY_OPTIONS = ["permitted: every condition that applies is met",
                  "forbidden: a condition is broken and no exception covers it",
                  "missing information: a fact needed to check a condition is not stated"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GpuABSP(ABSP):
    """ABSP (published scoring, unchanged) and its question-aware variant, with the proxy on the GPU when there is one."""

    def __init__(self):
        super().__init__()
        self.model.to(DEVICE)

    def _ids(self, words):
        ids, spans = [], []
        for w in words:
            t = self.tok.encode(" " + w, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t)))
            ids += t
        return ids, spans

    def _att(self, inp):
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([inp], device=DEVICE), output_attentions=True)
        return torch.stack(out.attentions).squeeze(1).mean((0, 1)).float().cpu().numpy()

    def plain(self, words):
        ids, spans = self._ids(words)
        tok = np.ones(len(ids))
        for a, b in chunk_bounds(spans, len(ids), self.window, True):
            if b - a >= 2:
                tok[a:b] = column_scores(self._att(ids[a:b]), "normalized")
        return np.array([tok[a:b].mean() for a, b in spans]), len(ids)

    def question(self, words, query):
        q = self.tok.encode(" " + query, add_special_tokens=False)[-200:]
        ids, spans = self._ids(words)
        tok, n = np.zeros(len(ids)), 0
        for a, b in chunk_bounds(spans, len(ids), self.window - len(q), True):
            A = self._att(ids[a:b] + q)
            tok[a:b] = A[b - a:, :b - a].mean(0)
            n += b - a + len(q)
        return np.array([tok[a:b].mean() for a, b in spans]), n


def bm25_scores(sents, query, k1=1.5, b=0.75):
    docs = [re.findall(r"[a-z0-9]+", s.lower()) for s in sents]
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    N, avg = len(docs), np.mean([len(d) for d in docs]) or 1
    df = Counter(t for d in docs for t in set(d))
    return [sum(math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * d.count(t) * (k1 + 1) / (d.count(t) + k1 * (1 - b + b * len(d) / avg))
                for t in q if t in df) for d in docs]


def top_words(idx, scores, B):
    return {idx[k] for k in np.argsort(scores)[-B:].tolist()}


def top_sentences(sents, scores, B):
    used, keep = 0, set()
    for i in np.argsort(scores)[::-1]:
        n = len(sents[i].split())
        if used + n <= B:
            keep |= {(int(i), j) for j in range(n)}
            used += n
    return keep


class Study:
    def __init__(self, decider, agent, small, absp, ll2):
        self.d, self.agents, self.absp, self.ll2 = decider, {"3b": agent, "0.5b": small}, absp, ll2

    # ---- decider
    def decide(self, x, text):
        """Returns (predicted index, logp list, tokens)."""
        if x["domain"] == "quality":
            o = x["options"]
            s = self.d.choose(self.d.chat(ANSWER_SYSTEM, ANSWER.format(note=" (shortened)" if text is not x["full"] else "", text=text,
                                                                     question=x["question"], o0=o[0], o1=o[1], o2=o[2], o3=o[3])), LETTERS)
        else:
            s = self.d.score(text, x["query"])
        return int(np.argmax(s["logp"])), s["logp"], s["tokens"]

    # ---- market
    def bids(self, x, cs, agent):
        out, toks = [], 0
        for c in cs:
            r = agent.choose(agent.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][i] for i in c), question=x["question"],
                                                                          options=" | ".join(x["options"]))), ("YES", "NO"))
            out.append(p_yes(r))
            toks += r["tokens"]
        return out, toks

    def values(self, x, cs, bids, qs):
        pos = {p: k for k, p in enumerate(x["idx"])}
        vals, caps = {}, {}
        for ci, c in enumerate(cs):
            words = [(i, j) for i in c for j, _ in enumerate(x["sents"][i].split())]
            s = np.array([qs[pos[p]] for p in words])
            s = s / s.mean() if s.mean() > 0 else np.ones_like(s)
            for p, v in zip(words, s):
                vals[(ci, p)] = bids[ci] * v
            caps[ci] = int(MAX_SHARE * len(words))
        return vals, caps

    def two_round(self, x, cs, b1, qs, B, agent):
        vals, caps = self.values(x, cs, b1, qs)
        kept1, _ = clear(vals, caps, B // 2, set())
        text1 = keep_words(x["sents"], kept1)
        _, lp, dtok = self.decide(x, text1)
        top = list(np.argsort(lp)[::-1][:2])
        used = Counter(ci for (ci, p) in vals if p in kept1)
        b2, toks = [], 0
        for ci, c in enumerate(cs):
            r = agent.choose(agent.chat("Answer with one word.", REBID.format(
                chunk=" ".join(x["sents"][i] for i in c), question=x["question"], x=LETTERS[top[0]], ox=x["options"][top[0]],
                y=LETTERS[top[1]], oy=x["options"][top[1]], evidence_block=EVIDENCE_BLOCK.format(evidence=" ".join(text1.split()[:600])),
                novel=", not already in that evidence,")), ("YES", "NO"))
            b2.append(p_yes(r))
            toks += r["tokens"]
        vals2, caps2 = self.values(x, cs, b2, qs)
        caps2 = {ci: max(0, caps2[ci] - used[ci]) for ci in caps2}
        kept2, _ = clear(vals2, caps2, B - len(kept1), kept1)
        return kept1 | kept2, toks, dtok

    # ---- one item
    def item(self, x):
        words = [w for s in x["sents"] for w in s.split()]
        n = len(words)
        sc_absp, ptok = self.absp.plain(words)
        sc_q, qtok = self.absp.question(words, x["qtext"])
        sc_ll2, ltok = self.ll2.word_scores(words)
        sc_bm25 = bm25_scores(x["sents"], x["qtext"])
        cs = chunks(x["sents"])
        b1 = {k: self.bids(x, cs, a) for k, a in self.agents.items()}
        row = {"id": x["id"], "cluster": x["cluster"], "domain": x["domain"], "y": x["y"], "words": n, "chunks": len(cs),
               "proxy_tokens": {"absp": ptok, "question": qtok, "llmlingua2": ltok}, "bid_tokens": {k: v[1] for k, v in b1.items()},
               "bids": {k: [round(b, 4) for b in v[0]] for k, v in b1.items()}, "methods": {}}
        pred, lp, t = self.decide(x, x["full"])
        row["methods"]["full"] = {"pred": pred, "logp": lp, "decider_tokens": t}
        for r in BUDGETS:
            B = ev.n_keep(n, r)
            sel = {"absp": (top_words(x["idx"], sc_absp, B), 0, 0), "question_absp": (top_words(x["idx"], sc_q, B), 0, 0),
                   "llmlingua2": (top_words(x["idx"], sc_ll2, B), 0, 0), "bm25": (top_sentences(x["sents"], sc_bm25, B), 0, 0)}
            vals, caps = self.values(x, cs, b1["3b"][0], sc_q)
            sel["market_1round"] = (clear(vals, caps, B, set())[0], 0, 0)
            sel["market_2round"] = self.two_round(x, cs, b1["3b"][0], sc_q, B, self.agents["3b"])
            sel["market_2round_0.5b"] = self.two_round(x, cs, b1["0.5b"][0], sc_q, B, self.agents["0.5b"])
            for name, (kept, atok, dtok1) in sel.items():
                text = keep_words(x["sents"], kept)
                pred, lp, t = self.decide(x, text)
                m = {"pred": pred, "logp": lp, "decider_tokens": t + dtok1, "agent_tokens": atok, "kept": len(kept)}
                if x["critical"]:
                    m["critical_kept"] = [sum((i, j) in kept for j in range(len(x["sents"][i].split()))) / max(1, len(x["sents"][i].split()))
                                          for i in x["critical"]]
                row["methods"][f"{name}@{r}"] = m
        return row

    def coa(self, x):
        evid, toks, capped, nw = chain_of_agents_mc(x["sents"], x["question"], x["options"], self.agents["3b"])
        pred, lp, t = self.decide(x, evid)
        return {"id": x["id"], "cluster": x["cluster"], "domain": x["domain"], "y": x["y"],
                "methods": {"chain_of_agents": {"pred": pred, "logp": lp, "decider_tokens": t, "agent_tokens": toks, "capped": capped, "workers": nw}}}


def policy_items(limit=None):
    out = []
    for x in load_data("mab_policy")[:limit]:
        sents = [s["text"] for s in x["spans"]]
        q = POLICY_Q.format(query=x["query"])
        out.append({"id": x["id"], "cluster": x.get("pair_id") or x["id"], "domain": "policy", "sents": sents, "idx": flat_index(sents),
                    "full": " ".join(sents), "query": x["query"], "question": q, "options": POLICY_OPTIONS,
                    "qtext": q + " " + " ".join(POLICY_OPTIONS), "y": "ADI".index(x["label"]), "critical": list(x["gold_critical"])})
    return out


def quality_items(limit=None):
    arts = fetch("dev")
    qs = questions(arts[24:84], 10 ** 6) if limit is None else questions(fetch("train"), limit)[:limit]
    return [{"id": q["id"], "cluster": q["article"], "domain": "quality", "sents": q["sents"], "idx": flat_index(q["sents"]),
             "full": " ".join(q["sents"]), "question": q["question"], "options": q["options"],
             "qtext": q["question"] + " " + " ".join(q["options"]), "y": q["y"], "critical": []} for q in qs]


def git_rev():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def run(a, study=None):
    out = pathlib.Path("results/mabsp_study_debug" if a.limit is not None else "results/mabsp_study")
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "limit": a.limit,
                   "models": {"decider": DECIDER, "agent": AGENT, "small": SMALL}, "budgets": BUDGETS}, open(meta, "w"), indent=1)
    st = study or Study(DecisionModel(DECIDER, LABELS3, max_input_tokens=12000), DecisionModel(AGENT, LABELS3, max_input_tokens=12000),
                        DecisionModel(SMALL, LABELS3, max_input_tokens=12000), GpuABSP(), LLMLingua2())
    pol, qua = policy_items(a.limit), quality_items(a.limit)
    plan = [("policy", pol, st.item), ("quality", qua, st.item), ("coa_policy", pol, st.coa), ("coa_quality", qua[:150], st.coa)]
    for name, xs, fn in plan:
        path = out / f"{name}.jsonl"
        done = {json.loads(s)["id"] for s in open(path)} if path.exists() else set()
        for k, x in enumerate(xs):
            if x["id"] in done:
                continue
            row = fn(x)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            if k % 20 == 0:
                print(f"{time.strftime('%H:%M:%S')} {name} {k + 1}/{len(xs)}", flush=True)
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["counts"] = {name: sum(1 for _ in open(out / f"{name}.jsonl")) for name, _, _ in plan}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--limit", type=int)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
