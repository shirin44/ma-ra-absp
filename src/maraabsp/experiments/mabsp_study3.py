"""MA-ABSP study 3 (plans/MA_ABSP_STUDY3.md): an adaptive second round on top of the sentence market. Writes raw rows only.

  python -m maraabsp.experiments.mabsp_study3 run [--limit N]      (--limit: debugging; writes to results/mabsp_study3_debug)
Rows are appended per item to results/mabsp_study3/{quality_tune,quality_test,policy_tune,policy_test}.jsonl; a restart skips
finished items. The threshold tau is NOT chosen here: the report picks it from the *_tune rows and applies it to the *_test rows."""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np

from ..compression import evidence as ev
from ..decision.model import DecisionModel
from .common import load_data
from .feasibility_auction2 import EVIDENCE_BLOCK, REBID, p_yes
from .feasibility_quality import LETTERS, chunks, fetch, flat_index, keep_words, questions
from .mabsp_study import AGENT, BUDGETS, DECIDER, DEVICE, LABELS3, MAX_SHARE, POLICY_OPTIONS, POLICY_Q, GpuABSP, Study, bm25_scores, git_rev, top_sentences
from .mabsp_study2 import sentence_means

OUT = "results/mabsp_study3"
SCORER = "bm25"        # fixed by study 2's result (plans/MA_ABSP_STUDY3.md, section 2): market_sent_bm25 68.7 > market_sent_qabsp 66.1 pooled QuALITY accuracy
RHO = 0.7              # share of the budget spent in round 1
POLICY3_SHA = "64a99d9e7f4ecc321db963db2f8e7c070142305c258f9a0023024471ad04e97f"   # plans/MA_ABSP_STUDY3.md


def split_train(arts):
    """Deterministic article split of QuALITY train: articles ordered by SHA-256 of their id; the first 50 tune, the other 100 test.
    The first article of the file (used by earlier sanity checks) is always in the tuning part."""
    ids = sorted({a["article_id"] for a in arts}, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    first = arts[0]["article_id"]
    tune = [first] + [i for i in ids if i != first][:49]
    return set(tune), set(ids) - set(tune)


def market(sents, cs, dens_by_chunk, B, taken=frozenset(), used=None, cap=MAX_SHARE):
    """Sentence market: values per word given per chunk as {sentence index: density}. Buys whole sentences in decreasing density,
    skipping any that do not fit the budget B or the chunk's cap (cap * chunk words, minus words it already sold)."""
    used = dict(used or {})
    capw = {ci: cap * sum(len(sents[i].split()) for i in c) for ci, c in enumerate(cs)}
    offers = sorted(((d, i, ci) for ci, ds in dens_by_chunk.items() for i, d in ds.items() if i not in taken), key=lambda t: (-t[0], t[1]))
    keep, spent = set(), 0
    for d, i, ci in offers:
        n = len(sents[i].split())
        if spent + n <= B and used.get(ci, 0) + n <= capw[ci]:
            keep.add(i)
            spent += n
            used[ci] = used.get(ci, 0) + n
    return keep, used


def densities(cs, bids, rel, normalise):
    out = {}
    for ci, c in enumerate(cs):
        r = np.array([rel[i] for i in c], float)
        if normalise:
            r = r / r.mean() if r.mean() > 0 else np.ones_like(r)
        out[ci] = {i: bids[ci] * float(v) for i, v in zip(c, r)}
    return out


def words_of(sents, keep):
    return {(i, j) for i in keep for j in range(len(sents[i].split()))}


def margin(logp):
    p = np.exp(np.array(logp) - np.max(logp))
    p = np.sort(p / p.sum())[::-1]
    return float(p[0] - p[1])


class Study3(Study):
    def __init__(self, decider, agent, absp):
        self.d, self.agents, self.absp = decider, {"3b": agent}, absp

    def rebids(self, x, cs, top, evidence):
        out, toks = [], 0
        for c in cs:
            r = self.agents["3b"].choose(self.agents["3b"].chat("Answer with one word.", REBID.format(
                chunk=" ".join(x["sents"][i] for i in c), question=x["question"], x=LETTERS[top[0]], ox=x["options"][top[0]],
                y=LETTERS[top[1]], oy=x["options"][top[1]], evidence_block=EVIDENCE_BLOCK.format(evidence=" ".join(evidence.split()[:600])),
                novel=", not already in that evidence,")), ("YES", "NO"))
            out.append(p_yes(r))
            toks += r["tokens"]
        return out, toks

    def item(self, x):
        sents = x["sents"]
        n = sum(len(s.split()) for s in sents)
        if SCORER == "bm25":
            rel, norm = bm25_scores(sents, x["qtext"]), False
        else:
            words = [w for s in sents for w in s.split()]
            rel, norm = sentence_means(sents, self.absp.question(words, x["qtext"])[0]), True
        bm = bm25_scores(sents, x["qtext"])
        cs = chunks(sents)
        b1, btok = self.bids(x, cs, self.agents["3b"])
        d1 = densities(cs, b1, rel, norm)
        row = {"id": x["id"], "cluster": x["cluster"], "domain": x["domain"], "y": x["y"], "words": n, "chunks": len(cs), "scorer": SCORER,
               "bid_tokens": btok, "bids": [round(b, 4) for b in b1], "methods": {}}
        pred, lp, t = self.decide(x, x["full"])
        row["methods"]["full"] = {"pred": pred, "logp": lp, "decider_tokens": t}
        for r in BUDGETS:
            B = ev.n_keep(n, r)
            res = {}
            one, _ = market(sents, cs, d1, B)
            res["one_round"] = (one, 0, 0)
            res["bm25"] = ({i for i, _ in top_sentences(sents, bm, B)}, 0, 0)
            # round 1 at RHO * B, then the decider's state
            k1, used1 = market(sents, cs, d1, int(RHO * B))
            text1 = keep_words(sents, words_of(sents, k1))
            _, lp1, dt1 = self.decide(x, text1)
            top = [int(i) for i in np.argsort(lp1)[::-1][:2]]
            rest = B - sum(len(sents[i].split()) for i in k1)
            # round-2 relevance: BM25 against the question and the two leading options
            o = x["options"]
            rel2 = bm25_scores(sents, x["question"] + " " + o[top[0]] + " " + o[top[1]])
            b2, rtok = self.rebids(x, cs, top, text1)
            mix = [(a + b) / 2 for a, b in zip(b1, b2)]
            k2, _ = market(sents, cs, densities(cs, mix, rel2, False), rest, taken=k1, used=used1)
            res["two_round"] = (k1 | k2, rtok, dt1)
            k2n, _ = market(sents, cs, densities(cs, b1, rel2, False), rest, taken=k1, used=used1)
            res["two_round_norebid"] = (k1 | k2n, 0, dt1)
            for name, (keep, atok, dtok) in res.items():
                kept = words_of(sents, keep)
                pred, lp, t = self.decide(x, keep_words(sents, kept))
                m = {"pred": pred, "logp": lp, "decider_tokens": t + dtok, "agent_tokens": atok, "kept": len(kept)}
                if x["critical"]:
                    m["critical_kept"] = [float(i in keep) for i in x["critical"]]
                row["methods"][f"{name}@{r}"] = m
            row["methods"][f"round1@{r}"] = {"logp": lp1, "margin": margin(lp1), "top": top, "decider_tokens": dt1}
        return row


def quality_items(limit=None):
    if limit is not None:
        return {"quality_test": _q(questions(fetch("train"), limit)[:limit])}
    tr = fetch("train")
    tune, test = split_train(tr)
    return {"quality_tune": _q(questions([a for a in tr if a["article_id"] in tune], 10 ** 6)),
            "quality_test": _q(questions([a for a in tr if a["article_id"] in test], 10 ** 6))}


def _q(qs):
    return [{"id": q["id"], "cluster": q["article"], "domain": "quality", "sents": q["sents"], "idx": flat_index(q["sents"]),
             "full": " ".join(q["sents"]), "question": q["question"], "options": q["options"],
             "qtext": q["question"] + " " + " ".join(q["options"]), "y": q["y"], "critical": []} for q in qs]


def _p(rows):
    out = []
    for x in rows:
        sents = [s["text"] for s in x["spans"]]
        q = POLICY_Q.format(query=x["query"])
        out.append({"id": x["id"], "cluster": x.get("pair_id") or x["id"], "domain": "policy", "sents": sents, "idx": flat_index(sents),
                    "full": " ".join(sents), "query": x["query"], "question": q, "options": POLICY_OPTIONS,
                    "qtext": q + " " + " ".join(POLICY_OPTIONS), "y": "ADI".index(x["label"]), "critical": list(x["gold_critical"])})
    return out


def policy_items(limit=None):
    if limit is not None:
        return {"policy_test": _p(load_data("mab_policy")[:limit])}
    if POLICY3_SHA and hashlib.sha256(pathlib.Path("data/mab_policy3.jsonl").read_bytes()).hexdigest() != POLICY3_SHA:
        raise RuntimeError("data/mab_policy3.jsonl does not match the pre-registered SHA-256")
    return {"policy_tune": _p(load_data("mab_policy")), "policy_test": _p(load_data("mab_policy3"))}


def run(a, study=None):
    out = pathlib.Path(OUT + "_debug" if a.limit is not None else OUT)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "limit": a.limit, "scorer": SCORER, "rho": RHO,
                   "models": {"decider": DECIDER, "agent": AGENT}, "budgets": BUDGETS}, open(meta, "w"), indent=1)
    st = study or Study3(DecisionModel(DECIDER, LABELS3, max_input_tokens=12000), DecisionModel(AGENT, LABELS3, max_input_tokens=12000), GpuABSP())
    plan = {**quality_items(a.limit), **policy_items(a.limit)}
    order = [k for k in ("quality_test", "policy_test", "quality_tune", "policy_tune") if k in plan]
    for name in order:
        xs = plan[name]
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
    m["counts"] = {name: sum(1 for _ in open(out / f"{name}.jsonl")) for name in order}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--limit", type=int)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
