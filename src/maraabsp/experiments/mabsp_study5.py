"""MA-ABSP study 5 (plans/MA_ABSP_STUDY5.md): what the market adds, against stronger baselines, on DetectiveQA. Writes raw rows only.

  python -m maraabsp.experiments.mabsp_study5 run --part a|b|c [--debug]

Part a: family A (Qwen) methods, LongLLMLingua (official package, separate environment .venv_lll, run first as a subprocess).
Part b: family B (Mistral-Nemo decider, Phi-3.5-mini bidders).
Part c: Chain of Agents with 14B throughout (study 4 subset and DetectiveQA), study 4 no-cap ablation from its stored bids,
        Qwen2.5-7B-Instruct-1M reading whole novels and the market / BM25 evidence.
--debug: technical check on concatenated QuALITY train articles (used before); writes to results/mabsp_study5_debug.
Rows are appended per question; a restart skips finished items."""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
import urllib.parse
import urllib.request

import numpy as np
import torch

from ..compression.baselines_long import chain_of_agents_mc
from ..decision.model import DecisionModel
from .feasibility_auction2 import p_yes
from .feasibility_quality import ANSWER, ANSWER_SYSTEM, BID, LETTERS, chunks, fetch, keep_words, sentences
from .mabsp_study import AGENT, DEVICE, LABELS3, bm25_scores, git_rev, top_sentences
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4, COA_CHUNK, COA_NOTE, DECIDER, PASSAGE_WORDS, Dense, fill_units, split_long, trunc_middle

OUT = "results/mabsp_study5"
MANIFEST = "data/detectiveqa_manifest.json"
DQA_URL = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
RERANK, RERANK_REV = "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
NEMO, NEMO_REV = "mistralai/Mistral-Nemo-Instruct-2407", "04d8a90549d23fc6bd7f642064003592df51e9b3"
PHI, PHI_REV = "microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77"
LONG, LONG_REV = "Qwen/Qwen2.5-7B-Instruct-1M", "e28526f7bb80e2a9c8af03b831a9af3812f18fba"
DENSE_TOPK = 200                     # dense_rerank: candidates passed to the reranker
CLUE_SHARE = 0.5                     # a clue paragraph counts as kept if at least half its words are in the evidence
PREFILL = 16384                      # 7B-1M: tokens per prefill step
LLL_PY, LLL_SCRIPT = ".venv_lll/bin/python", "scripts/longllmlingua_compress.py"
METHODS_A = ("market", "bids_only", "market_nocap", "llm_rerank", "bm25", "dense", "dense_rerank", "trunc_middle")
METHODS_B = ("market", "bm25", "dense_rerank")
EXTRACTIVE = set(METHODS_A)          # clue coverage is reported for these (longllmlingua is token-level)


# ---------------------------------------------------------------------------------------------------------------- data
def fetch_dqa(cache=None):
    """All manifest files, downloaded at the pinned revision and checked against their SHA-256. Returns {path: text}."""
    man = json.load(open(MANIFEST))
    cache = pathlib.Path(cache or os.environ.get("TMPDIR", "/tmp")) / "detectiveqa"
    out = {}
    for path, sha in man["files"].items():
        f = cache / path
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            url = DQA_URL.format(repo=man["repo"], rev=man["revision"], path=urllib.parse.quote(path))
            f.write_bytes(urllib.request.urlopen(url, timeout=600).read())
        raw = f.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f"{path} does not match the registered SHA-256")
        out[path] = raw.decode()
    return out


def paragraphs(text):
    """Novel text with numbered lines '[n] ...' -> paragraph texts in order (numbers removed). Unnumbered lines join the previous one."""
    paras = []
    for line in text.split("\n"):
        m = re.match(r"^\[(\d+)\]\s?(.*)$", line)
        if m:
            if int(m.group(1)) != len(paras) + 1:
                raise ValueError(f"paragraph numbering breaks at {m.group(1)}")
            paras.append(m.group(2).strip())
        elif line.strip() and paras:
            paras[-1] += " " + line.strip()
    return paras


def novel_units(paras):
    """Sentences of every paragraph (split as in studies 1 to 4, with amendment 1's split of over-long sentences) and the
    paragraph index of each sentence. Empty paragraphs contribute no sentences."""
    sents, para_of = [], []
    for k, p in enumerate(paras):
        ss = split_long(sentences(p)) if p.strip() else []
        sents += ss
        para_of += [k] * len(ss)
    return sents, para_of


def build_items(files):
    """Items per plan section 2. Returns (items, excluded {reason: [ids]}). Order: novels by number, annotator-written first."""
    novels = {p.split("/")[1].split("-")[0]: t for p, t in files.items() if p.startswith("novel_data_en/")}
    cache, items, bad, seen = {}, [], {}, set()
    for kind, tag in (("human_anno", "h"), ("AIsup_anno", "a")):
        paths = sorted((p for p in files if p.startswith(f"anno_data_en/{kind}/")), key=lambda p: int(p.rsplit("/", 1)[1][:-5]))
        for path in paths:
            stem = path.rsplit("/", 1)[1][:-5]
            for rec in json.loads(files[path]):
                nid = str(rec["novel_id"])
                for k, q in enumerate(rec["questions"]):
                    qid = f"{stem}-{tag}{k}"
                    reason = None
                    o = q.get("options")
                    if nid != stem or nid not in novels:
                        reason = "novel_id"
                    elif not isinstance(o, dict) or set(o) != set(LETTERS) or any(not str(v).strip() for v in o.values()):
                        reason = "options"
                    elif q.get("answer") not in LETTERS:
                        reason = "answer"
                    elif (nid, q["question"].strip()) in seen:
                        reason = "duplicate"
                    if reason:
                        bad.setdefault(reason, []).append(qid)
                        continue
                    seen.add((nid, q["question"].strip()))
                    if nid not in cache:
                        paras = paragraphs(novels[nid])
                        cache[nid] = (len(paras), *novel_units(paras))
                    npar, sents, para_of = cache[nid]
                    clues = sorted({int(x) - 1 for x in q["clue_position"] if 1 <= int(x) <= npar})
                    ap = int(q["answer_position"])
                    opts = [str(o[L]).strip() for L in LETTERS]
                    items.append({"id": qid, "cluster": nid, "source": tag, "sents": sents, "para_of": para_of,
                                  "question": q["question"].strip(), "options": opts, "qtext": q["question"].strip() + " " + " ".join(opts),
                                  "y": LETTERS.index(q["answer"]), "clues": clues, "answer_para": ap - 1 if 1 <= ap <= npar else None})
    return items, bad


def debug_items(limit):
    """Technical check only: QuALITY train articles (used before) concatenated to about 60,000 words; every 5 sentences form a
    'paragraph'; clue paragraphs are fixed placeholders."""
    arts, text = fetch("train"), []
    for a in arts:
        text.append(a["article"])
        if sum(len(t.split()) for t in text) > 60000:
            break
    ss = sentences(" ".join(text))
    paras = [" ".join(ss[k:k + 5]) for k in range(0, len(ss), 5)]
    sents, para_of = novel_units(paras)
    return [{"id": q["question_unique_id"], "cluster": "debug", "source": "d", "sents": sents, "para_of": para_of,
             "question": q["question"], "options": q["options"], "qtext": q["question"] + " " + " ".join(q["options"]),
             "y": q["gold_label"] - 1, "clues": [3, 10], "answer_para": 20} for q in arts[0]["questions"][:limit]]


# ------------------------------------------------------------------------------------------------------------ measures
def clue_cover(x, kept):
    """(clue paragraphs kept, answer paragraph kept) for a set of kept (sentence, word) positions."""
    total, have = {}, {}
    for i, s in enumerate(x["sents"]):
        p = x["para_of"][i]
        total[p] = total.get(p, 0) + len(s.split())
    for i, _ in kept:
        p = x["para_of"][i]
        have[p] = have.get(p, 0) + 1
    ok = {p for p in total if total[p] and have.get(p, 0) >= CLUE_SHARE * total[p]}
    return sum(p in ok for p in x["clues"]), (x["answer_para"] in ok) if x["answer_para"] is not None else None


def cut_words(text, B):
    w = text.split()
    return " ".join(w[:B]), len(w) > B


# -------------------------------------------------------------------------------------------------------------- models
class FoldedModel(DecisionModel):
    """Family B: the system instruction is placed at the start of the user turn (one template for both models)."""
    def chat(self, system, user):
        return self.tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}], tokenize=False, add_generation_prompt=True)


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(RERANK, revision=RERANK_REV, device=DEVICE, max_length=512)

    def scores(self, query, passages):
        return [float(s) for s in self.m.predict([(query, p) for p in passages], batch_size=32)]


class Study5:
    def __init__(self, decider, agent, dense, reranker):
        self.d, self.agent, self.dense, self.rr = decider, agent, dense, reranker

    def decide(self, x, text, note=" (shortened)", d=None):
        d, o = d or self.d, x["options"]
        s = d.choose(d.chat(ANSWER_SYSTEM, ANSWER.format(note=note, text=text, question=x["question"], o0=o[0], o1=o[1], o2=o[2], o3=o[3])), LETTERS)
        return int(np.argmax(s["logp"])), s["logp"], s["tokens"]

    def p_units(self, x, units):
        """P(YES) of the bid prompt for each unit (a list of sentence indices), and the tokens read."""
        out, toks = [], 0
        for u in units:
            r = self.agent.choose(self.agent.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][i] for i in u), question=x["question"],
                                                                                   options=" | ".join(x["options"]))), ("YES", "NO"))
            out.append(p_yes(r))
            toks += r["tokens"]
        return out, toks

    def dense_rerank(self, x, ps, dn):
        top = [int(k) for k in np.argsort(-np.asarray(dn), kind="stable")[:DENSE_TOPK]]
        rk = self.rr.scores(x["qtext"], [" ".join(x["sents"][i] for i in ps[k]) for k in top])
        return [ps[k] for k in top], rk

    def _record(self, row, x, name, B, kept):
        assert len(kept) <= B, name
        pred, lp, t = self.decide(x, keep_words(x["sents"], kept))
        c, a = clue_cover(x, kept)
        row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept), "clues_kept": c, "answer_kept": a}

    def item(self, x, methods, lll=None):
        sents = x["sents"]
        cs, ps = chunks(sents), chunks(sents, PASSAGE_WORDS)
        bm = bm25_scores(sents, x["qtext"])
        bids, tb = self.p_units(x, cs)
        dn = self.dense.scores(x["cluster"], [" ".join(sents[i] for i in p) for p in ps], x["qtext"])
        rr_units, rr = self.dense_rerank(x, ps, dn)
        row = {"id": x["id"], "cluster": x["cluster"], "source": x["source"], "y": x["y"], "words": sum(len(s.split()) for s in sents),
               "chunks": len(cs), "passages": len(ps), "clues": len(x["clues"]), "answer_para": x["answer_para"] is not None,
               "bids": [round(b, 6) for b in bids], "tokens": {"bids": tb}, "methods": {}}
        if "llm_rerank" in methods:
            lr, row["tokens"]["llm_rerank"] = self.p_units(x, ps)
        pred, lp, t = self.decide(x, "(none)", note=" (not provided)")
        row["methods"]["none"] = {"pred": pred, "logp": lp, "decider_tokens": t}
        for B in BUDGETS4:
            sel = {"market": lambda: sentence_market(sents, cs, bids, bm, B)[0],
                   "bids_only": lambda: fill_units(sents, cs, bids, B),
                   "market_nocap": lambda: sentence_market(sents, cs, bids, bm, B, cap=1.0)[0],
                   "llm_rerank": lambda: fill_units(sents, ps, lr, B),
                   "bm25": lambda: top_sentences(sents, bm, B),
                   "dense": lambda: fill_units(sents, ps, dn, B),
                   "dense_rerank": lambda: fill_units(sents, rr_units, rr, B),
                   "trunc_middle": lambda: trunc_middle(sents, B)}
            for name in methods:
                self._record(row, x, name, B, sel[name]())
            if lll is not None:
                text, cut = cut_words(lll[(x["id"], B)]["text"], B)
                pred, lp, t = self.decide(x, text)
                row["methods"][f"longllmlingua@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(text.split()), "cut": cut,
                                                        "compressed_tokens": lll[(x["id"], B)]["compressed_tokens"]}
        return row

    def coa(self, x, worker):
        evid, toks, capped, nw = chain_of_agents_mc(x["sents"], x["question"], x["options"], worker, COA_CHUNK, COA_NOTE)
        pred, lp, t = self.decide(x, evid)
        return {"id": x["id"], "cluster": x["cluster"], "y": x["y"],
                "methods": {"coa14": {"pred": pred, "logp": lp, "decider_tokens": t, "agent_tokens": toks, "capped": capped, "workers": nw}}}


class LongReader:
    """Qwen2.5-7B-Instruct-1M reading a whole novel: the prompt up to the question is prefilled once per novel (in PREFILL-token
    steps) and its cache is reused for every question of that novel (cropped back after each)."""
    def __init__(self, dm):
        self.dm, self.key, self.cache, self.n = dm, None, None, 0

    def ids(self, x):
        """Token ids of the whole prompt (tokenized once, as a direct read would be) and the number of leading tokens that belong to
        the text: those of the prompt up to the question, minus a margin of 8 tokens so that the boundary never splits a merge."""
        o = x["options"]
        full = self.dm.chat(ANSWER_SYSTEM, ANSWER.format(note="", text=" ".join(x["sents"]), question=x["question"], o0=o[0], o1=o[1], o2=o[2], o3=o[3]))
        ids = self.dm.tok(full, add_special_tokens=False).input_ids
        pre = self.dm.tok(full[:full.rindex("\n\nQuestion: ")], add_special_tokens=False).input_ids
        return ids, len(pre) - 8

    def decide(self, x):
        from transformers import DynamicCache
        ids, P = self.ids(x)
        m, tok, dev = self.dm.model, self.dm.tok, self.dm.device
        with torch.no_grad():
            if self.key != x["cluster"]:
                self.cache, self.key = None, None
                torch.cuda.empty_cache() if dev == "cuda" else None
                cache = DynamicCache()
                for k in range(0, P, PREFILL):
                    m(input_ids=torch.tensor([ids[k:min(k + PREFILL, P)]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
                self.cache, self.key, self.n, self.prefix = cache, x["cluster"], P, ids[:P]
            if ids[:self.n] != self.prefix:
                raise ValueError("the cached text tokens differ from this question's prompt")
            sid = torch.tensor([ids[self.n:]], device=dev)
            logits = m(input_ids=sid, past_key_values=self.cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            self.cache.crop(-int(sid.shape[1]))              # transformers 5: a negative value removes that many tokens
            assert self.cache.get_seq_length() == self.n
        first = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]
        lp = torch.log_softmax(logits.float().cpu(), dim=-1)[first].tolist()
        if not np.all(np.isfinite(lp)):
            raise FloatingPointError("non-finite label log-probabilities")
        return int(np.argmax(lp)), lp, self.n + int(sid.shape[1])


# ----------------------------------------------------------------------------------------------------------------- run
def append_rows(path, xs, fn, label):
    done = {json.loads(s)["id"] for s in open(path)} if path.exists() else set()
    for k, x in enumerate(xs):
        if x["id"] in done:
            continue
        row = fn(x)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {label} {k + 1}/{len(xs)}", flush=True)


def lll_inputs(items, d):
    """Inputs for scripts/longllmlingua_compress.py: each novel's 400-word chunks once, and the questions."""
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "novels.jsonl", "w") as f:
        for c in dict.fromkeys(x["cluster"] for x in items):
            x = next(y for y in items if y["cluster"] == c)
            f.write(json.dumps({"cluster": c, "chunks": [" ".join(x["sents"][i] for i in u) for u in chunks(x["sents"])]}) + "\n")
    with open(d / "questions.jsonl", "w") as f:
        for x in items:
            f.write(json.dumps({"id": x["id"], "cluster": x["cluster"], "question": x["qtext"], "budgets": BUDGETS4}) + "\n")


def lll_todo(out, items):
    """Amendment 1 (plan section 11): the questions LongLLMLingua must compress, and where their hashes go. A first run compresses every
    question into lll.jsonl; a restart compresses only questions without a Part A row, into lll_resume.jsonl, leaving lll.jsonl as it is."""
    p = out / "main_a.jsonl"
    done = {json.loads(s)["id"] for s in open(p)} if p.exists() else set()
    return [x for x in items if x["id"] not in done], out / ("lll_resume.jsonl" if done else "lll.jsonl")


def load_lll(path):
    out = {}
    for s in open(path):
        r = json.loads(s)
        out[(r["id"], r["B"])] = r
    return out


def meta_write(out, part, extra):
    meta = out / f"meta_{part}.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, **extra}, open(meta, "w"), indent=1)
    else:
        m = json.load(open(meta))
        m.setdefault("resumed", []).append({"git": git_rev(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        json.dump(m, open(meta, "w"), indent=1)
    return meta


def meta_end(meta, out, part, files):
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["counts"] = {f: sum(1 for _ in open(out / f)) for f in files if (out / f).exists()}
    json.dump(m, open(meta, "w"), indent=1)
    (out / f"done_{part}").write_text(m["end"] + "\n")


def top_tokens(dm, text, k=5):
    """Debug only: the k most likely next tokens, to check that the label tokens are the ones the model uses."""
    ids = dm._ids(text).to(dm.device)
    with torch.no_grad():
        lg = dm.model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
    return [dm.tok.decode([int(i)]) for i in torch.topk(lg, k).indices]


def run_a(a, out, items, bad, study=None, lll=None):
    meta = meta_write(out, "a", {"data": json.load(open(MANIFEST))["revision"], "debug": a.debug, "excluded": bad, "items": len(items),
                                 "models": {"decider": DECIDER, "agent": AGENT, "dense": "bge-base (study 4)", "reranker": f"{RERANK}@{RERANK_REV}"},
                                 "budgets": BUDGETS4, "dense_topk": DENSE_TOPK, "clue_share": CLUE_SHARE})
    if lll is None:
        d = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "lll"
        todo, lp = lll_todo(out, items)                         # amendment 1: on a restart, compress only questions without a row
        lll = {}
        if todo:
            lll_inputs(todo, d)
            subprocess.run([LLL_PY, LLL_SCRIPT, str(d / "novels.jsonl"), str(d / "questions.jsonl"), str(d / "texts.jsonl"), AGENT], check=True)
            lll = load_lll(d / "texts.jsonl")
        with open(lp, "w") as f:                                # compressed texts are kept on the instance only; this file has their hashes
            for (i, B), r in lll.items():
                f.write(json.dumps({k: v for k, v in r.items() if k != "text"} | {"sha256": hashlib.sha256(r["text"].encode()).hexdigest()}) + "\n")
    if study is None:
        study = Study5(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16),
                       DecisionModel(AGENT, LABELS3, max_input_tokens=16000), Dense(), Reranker())
        if a.debug:
            x = items[0]
            json.dump({"decider_top": top_tokens(study.d, study.d.chat(ANSWER_SYSTEM, ANSWER.format(note="", text=" ".join(x["sents"][:40]),
                       question=x["question"], o0=x["options"][0], o1=x["options"][1], o2=x["options"][2], o3=x["options"][3]))),
                       "agent_top": top_tokens(study.agent, study.agent.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][:20]),
                       question=x["question"], options=" | ".join(x["options"]))))}, open(out / "debug_tokens_a.json", "w"), indent=1)
    append_rows(out / "main_a.jsonl", items, lambda x: study.item(x, METHODS_A, lll), "a")
    meta_end(meta, out, "a", ["main_a.jsonl", "lll.jsonl"])


def run_b(a, out, items, study=None):
    meta = meta_write(out, "b", {"debug": a.debug, "items": len(items), "models": {"decider": f"{NEMO}@{NEMO_REV}", "agent": f"{PHI}@{PHI_REV}"},
                                 "budgets": BUDGETS4})
    if study is None:
        study = Study5(FoldedModel(NEMO, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16, revision=NEMO_REV, tok_kwargs={"fix_mistral_regex": True}),
                       FoldedModel(PHI, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16, revision=PHI_REV), Dense(), Reranker())
        if a.debug:
            x = items[0]
            json.dump({"decider_top": top_tokens(study.d, study.d.chat(ANSWER_SYSTEM, ANSWER.format(note="", text=" ".join(x["sents"][:40]),
                       question=x["question"], o0=x["options"][0], o1=x["options"][1], o2=x["options"][2], o3=x["options"][3]))),
                       "agent_top": top_tokens(study.agent, study.agent.chat("Answer with one word.", BID.format(chunk=" ".join(x["sents"][:20]),
                       question=x["question"], options=" | ".join(x["options"]))))}, open(out / "debug_tokens_b.json", "w"), indent=1)
    append_rows(out / "main_b.jsonl", items, lambda x: study.item(x, METHODS_B), "b")
    meta_end(meta, out, "b", ["main_b.jsonl"])


def first_per_novel(items):
    first = {}
    for x in items:
        first.setdefault(x["cluster"], x)
    return list(first.values())


def run_c(a, out, items, inf_items=None, s4_rows=None, a_rows=None, coa_study=None, long_dm=None):
    """Chain of Agents 14B (study 4 subset, then one question per DetectiveQA novel); study 4 no-cap ablation; 7B-1M reading."""
    from . import mabsp_study4 as m4
    if inf_items is None:
        inf_items = m4.to_items(m4.fetch_infbench())[0] if not a.debug else []
    if s4_rows is None:
        s4_rows = [json.loads(s) for s in open(m4.OUT + "/main.jsonl")] if not a.debug else []
    if a_rows is None:
        a_rows = {json.loads(s)["id"]: json.loads(s) for s in open(out / "main_a.jsonl")}
    planned = json.load(open(m4.OUT + "/meta.json"))["coa"]["planned_ids"] if not a.debug else []
    byid = {x["id"]: x for x in inf_items}
    meta = meta_write(out, "c", {"debug": a.debug, "models": {"coa": DECIDER, "long": f"{LONG}@{LONG_REV}"}, "coa_chunk_words": COA_CHUNK,
                                 "coa_note_tokens": COA_NOTE, "s4_subset": planned, "prefill": PREFILL})
    st = coa_study or Study5(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), None, None, None)
    append_rows(out / "c_coa_s4.jsonl", [byid[i] for i in planned], lambda x: st.coa(x, st.d), "coa_s4")
    append_rows(out / "c_coa_dqa.jsonl", first_per_novel(items), lambda x: st.coa(x, st.d), "coa_dqa")

    def nocap(r):                                    # study 4's stored (rounded) bids; `market_r` re-runs the market from them
        x = byid[r["id"]]
        sents, cs = x["sents"], chunks(x["sents"])
        bm = bm25_scores(sents, x["qtext"])
        row = {"id": r["id"], "cluster": r["cluster"], "y": r["y"], "methods": {}}
        for B in BUDGETS4:
            for name, cap in (("market_r", 0.5), ("market_nocap", 1.0)):
                kept = sentence_market(sents, cs, r["bids"], bm, B, cap=cap)[0]
                pred, lp, t = st.decide(x, keep_words(sents, kept))
                row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
        return row
    append_rows(out / "c_nocap_s4.jsonl", [r for r in s4_rows if r["id"] in byid], nocap, "nocap_s4")
    if coa_study is None:
        del st
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    dm = long_dm or DecisionModel(LONG, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16, revision=LONG_REV)
    reader, ev = LongReader(dm), Study5(dm, None, None, None)

    def long_row(x):
        pred, lp, t = reader.decide(x)
        row = {"id": x["id"], "cluster": x["cluster"], "y": x["y"], "methods": {"full": {"pred": pred, "logp": lp, "decider_tokens": t}}}
        r, sents = a_rows[x["id"]], x["sents"]
        cs, bm = chunks(sents), bm25_scores(sents, x["qtext"])
        for B in BUDGETS4:
            for name, kept in (("market", sentence_market(sents, cs, r["bids"], bm, B)[0]), ("bm25", top_sentences(sents, bm, B))):
                pred, lp, t = ev.decide(x, keep_words(sents, kept))
                row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
        return row
    append_rows(out / "c_long.jsonl", [x for x in items if x["id"] in a_rows], long_row, "long")
    meta_end(meta, out, "c", ["c_coa_s4.jsonl", "c_coa_dqa.jsonl", "c_nocap_s4.jsonl", "c_long.jsonl"])


def run(a):
    out = pathlib.Path(OUT + "_debug" if a.debug else OUT)
    out.mkdir(parents=True, exist_ok=True)
    items, bad = (debug_items(2), {}) if a.debug else build_items(fetch_dqa())
    if a.part == "a":
        run_a(a, out, items, bad)
    elif a.part == "b":
        run_b(a, out, items)
    else:
        run_c(a, out, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--part", choices=["a", "b", "c"], required=True)
    ap.add_argument("--debug", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
