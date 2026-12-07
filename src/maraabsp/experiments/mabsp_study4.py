"""MA-ABSP study 4 (plans/MA_ABSP_STUDY4.md): documents too long for the decider (InfiniteBench En.MC). Writes raw rows only.

  python -m maraabsp.experiments.mabsp_study4 run [--limit N]      (--limit: technical check on concatenated QuALITY train
                                                                    articles; writes to results/mabsp_study4_debug)
Rows are appended per question to results/mabsp_study4/main.jsonl, then Chain of Agents rows to coa.jsonl (subset, section 6
of the plan). A restart skips finished items."""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

import numpy as np
import torch

from ..compression.baselines_long import chain_of_agents_mc
from ..decision.model import DecisionModel
from .feasibility_auction2 import p_yes
from .feasibility_quality import ANSWER, ANSWER_SYSTEM, BID, CHUNK_WORDS, LETTERS, chunks, fetch, keep_words, sentences
from .mabsp_study import AGENT, DEVICE, LABELS3, SMALL, bm25_scores, git_rev, top_sentences
from .mabsp_study2 import sentence_market

OUT = "results/mabsp_study4"
DECIDER = "Qwen/Qwen2.5-14B-Instruct"
DENSE, DENSE_REV = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
DENSE_QUERY = "Represent this sentence for searching relevant passages: "
BUDGETS4 = (2000, 4000, 8000)               # evidence budgets in words
PASSAGE_WORDS = 100                         # dense retrieval unit (sentence-aligned)
COA_CHUNK, COA_NOTE, COA_MAX, COA_DEADLINE_MIN = 6000, 256, 30, 380
INF_URL = ("https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench/resolve/"
           "90f0394333616266d9fe85824ceaf505093cbaa5/longbook_choice_eng.jsonl")
INF_SHA = "d2e646822a3d40dc329e57894d81cf9c527503e963ba06567c3eaaccf78f87fe"   # plans/MA_ABSP_STUDY4.md (Hugging Face LFS oid)
MAIN_METHODS = ("market", "market_05b", "trunc_middle", "bm25", "dense", "bids_only")


def fetch_infbench(path=None):
    raw = pathlib.Path(path).read_bytes() if path else urllib.request.urlopen(INF_URL, timeout=600).read()
    if hashlib.sha256(raw).hexdigest() != INF_SHA:
        raise RuntimeError("InfiniteBench En.MC does not match the pre-registered SHA-256")
    return [json.loads(line) for line in raw.decode().split("\n") if line.strip()]


def split_long(sents, words=CHUNK_WORDS):
    """Amendment 1 (plan section 8): a "sentence" longer than one chunk (unpunctuated text) is split into consecutive pieces of
    at most `words` words, so every chunk fits its agent. Sentences of at most `words` words are unchanged."""
    out = []
    for s in sents:
        w = s.split()
        out.extend([s] if len(w) <= words else [" ".join(w[k:k + words]) for k in range(0, len(w), words)])
    return out


def to_items(rows):
    """Rows whose answer is exactly one option; the cluster is the novel (SHA-256 of its text). Returns (items, excluded ids)."""
    items, bad, cache = [], [], {}
    for r in rows:
        ans = r["answer"][0] if isinstance(r["answer"], list) and len(r["answer"]) == 1 else None
        if ans not in r["options"] or len(r["options"]) != 4:
            bad.append(r["id"])
            continue
        h = hashlib.sha256(r["context"].encode()).hexdigest()
        if h not in cache:
            cache = {h: split_long(sentences(r["context"]))}             # rows of one novel are consecutive; keep one novel in memory
        items.append({"id": str(r["id"]), "cluster": h[:16], "sents": cache[h], "question": r["input"], "options": r["options"],
                      "qtext": r["input"] + " " + " ".join(r["options"]), "y": r["options"].index(ans)})
    return items, bad


def coa_subset(items):
    """The first question (file order) of each novel, novels in SHA-256 order, at most COA_MAX."""
    first = {}
    for x in items:
        first.setdefault(x["cluster"], x)
    return [first[c] for c in sorted(first)][:COA_MAX]


def words_of(sents, keep):
    return {(i, j) for i in keep for j in range(len(sents[i].split()))}


def trunc_middle(sents, B):
    pos = [(i, j) for i, s in enumerate(sents) for j, _ in enumerate(s.split())]
    return set(pos) if len(pos) <= B else set(pos[:B // 2]) | set(pos[len(pos) - (B - B // 2):])


def fill_units(sents, units, scores, B):
    """Whole units (lists of sentence indices) in decreasing score (ties: earlier unit), skipping any that does not fit B."""
    keep, used = set(), 0
    for u in sorted(range(len(units)), key=lambda k: (-scores[k], k)):
        n = sum(len(sents[i].split()) for i in units[u])
        if used + n <= B:
            keep |= set(units[u])
            used += n
    return words_of(sents, keep)


class Dense:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(DENSE, revision=DENSE_REV, device=DEVICE)
        self.last = (None, None)

    def scores(self, key, passages, query):
        if self.last[0] != key:
            self.last = (key, self.m.encode(passages, batch_size=128, normalize_embeddings=True, convert_to_numpy=True))
        q = self.m.encode([DENSE_QUERY + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return (self.last[1] @ q).tolist()


class Study4:
    def __init__(self, decider, agent, small, dense):
        self.d, self.agents, self.dense = decider, {"3b": agent, "05b": small}, dense

    def decide(self, x, text, note=" (shortened)"):
        o = x["options"]
        s = self.d.choose(self.d.chat(ANSWER_SYSTEM, ANSWER.format(note=note, text=text, question=x["question"],
                                                                   o0=o[0], o1=o[1], o2=o[2], o3=o[3])), LETTERS)
        return int(np.argmax(s["logp"])), s["logp"], s["tokens"]

    def bids(self, x, cs, agent):
        out, toks = [], 0
        for c in cs:
            r = agent.choose(agent.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][i] for i in c), question=x["question"],
                                                                          options=" | ".join(x["options"]))), ("YES", "NO"))
            out.append(p_yes(r))
            toks += r["tokens"]
        return out, toks

    def item(self, x):
        sents = x["sents"]
        n = sum(len(s.split()) for s in sents)
        cs = chunks(sents)
        ps = chunks(sents, PASSAGE_WORDS)
        bm = bm25_scores(sents, x["qtext"])
        b3, t3 = self.bids(x, cs, self.agents["3b"])
        b05, t05 = self.bids(x, cs, self.agents["05b"])
        dn = self.dense.scores(x["cluster"], [" ".join(sents[i] for i in p) for p in ps], x["qtext"])
        row = {"id": x["id"], "cluster": x["cluster"], "y": x["y"], "words": n, "sentences": len(sents), "chunks": len(cs), "passages": len(ps),
               "bid_tokens": {"3b": t3, "05b": t05}, "bids": [round(b, 4) for b in b3], "methods": {}}
        pred, lp, t = self.decide(x, "(none)", note=" (not provided)")
        row["methods"]["none"] = {"pred": pred, "logp": lp, "decider_tokens": t}
        for B in BUDGETS4:
            sel = {"market": sentence_market(sents, cs, b3, bm, B)[0], "market_05b": sentence_market(sents, cs, b05, bm, B)[0],
                   "trunc_middle": trunc_middle(sents, B), "bm25": top_sentences(sents, bm, B), "dense": fill_units(sents, ps, dn, B),
                   "bids_only": fill_units(sents, cs, b3, B)}
            for name, kept in sel.items():
                assert len(kept) <= B, name
                pred, lp, t = self.decide(x, keep_words(sents, kept))
                row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
        return row

    def coa(self, x):
        evid, toks, capped, nw = chain_of_agents_mc(x["sents"], x["question"], x["options"], self.agents["3b"], COA_CHUNK, COA_NOTE)
        pred, lp, t = self.decide(x, evid)
        return {"id": x["id"], "cluster": x["cluster"], "y": x["y"],
                "methods": {"chain_of_agents": {"pred": pred, "logp": lp, "decider_tokens": t, "agent_tokens": toks, "capped": capped, "workers": nw}}}


def debug_items(limit):
    """Technical check only: QuALITY train articles (used before) concatenated to about 60,000 words; questions of the first article."""
    arts, text = fetch("train"), []
    for a in arts:
        text.append(a["article"])
        if sum(len(t.split()) for t in text) > 60000:
            break
    sents = sentences(" ".join(text))
    return [{"id": q["question_unique_id"], "cluster": "debug", "sents": sents, "question": q["question"], "options": q["options"],
             "qtext": q["question"] + " " + " ".join(q["options"]), "y": q["gold_label"] - 1} for q in arts[0]["questions"][:limit]]


def run(a, study=None, items=None):
    t0 = time.time()
    out = pathlib.Path(OUT + "_debug" if a.limit is not None else OUT)
    out.mkdir(parents=True, exist_ok=True)
    if items is None:
        if a.limit is not None:
            items, bad = debug_items(a.limit), []
        else:
            items, bad = to_items(fetch_infbench())
    else:
        bad = []
    coa = coa_subset(items) if a.limit is None else items[:1]
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "limit": a.limit, "data_sha": INF_SHA,
                   "models": {"decider": DECIDER, "agent": AGENT, "small": SMALL, "dense": f"{DENSE}@{DENSE_REV}"}, "budgets": BUDGETS4,
                   "excluded": bad, "coa": {"chunk_words": COA_CHUNK, "note_tokens": COA_NOTE, "max": COA_MAX, "deadline_min": COA_DEADLINE_MIN,
                                            "planned_ids": [x["id"] for x in coa]}}, open(meta, "w"), indent=1)
    else:                                                      # a restart: record which code finished the run
        m = json.load(open(meta))
        m.setdefault("resumed", []).append({"git": git_rev(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        json.dump(m, open(meta, "w"), indent=1)
    st = study or Study4(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16),
                         DecisionModel(AGENT, LABELS3, max_input_tokens=12000), DecisionModel(SMALL, LABELS3, max_input_tokens=12000), Dense())
    for name, xs, fn in (("main", items, st.item), ("coa", coa, st.coa)):
        path = out / f"{name}.jsonl"
        done = {json.loads(s)["id"] for s in open(path)} if path.exists() else set()
        for k, x in enumerate(xs):
            if x["id"] in done:
                continue
            if name == "coa" and time.time() - t0 > 60 * COA_DEADLINE_MIN:
                print(f"{time.strftime('%H:%M:%S')} coa deadline reached after {k} items", flush=True)
                break
            row = fn(x)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{time.strftime('%H:%M:%S')} {name} {k + 1}/{len(xs)}", flush=True)
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["counts"] = {name: sum(1 for _ in open(out / f"{name}.jsonl")) for name in ("main", "coa") if (out / f"{name}.jsonl").exists()}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--limit", type=int)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
