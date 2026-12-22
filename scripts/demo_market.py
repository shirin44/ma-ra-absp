#!/usr/bin/env python3
"""Local MA-ABSP demonstration: no AWS. Walks one real DetectiveQA question (142-h3) through every step: chunking, agent bids, sentence relevance, density, market allocation under the budget and chunk caps, the
selected evidence, and the decision.

  .venv/bin/python scripts/demo_market.py                  DETERMINISTIC (default): saved 3B bids and saved 14B decisions from
                                                            study 5; the allocation is recomputed and checked against the saved run.
  .venv/bin/python scripts/demo_market.py --budget 4000    any of 2000 / 4000 / 8000 (the saved decisions exist for these)
  .venv/bin/python scripts/demo_market.py --live --max-chunks 40
                                                            LIVE, ILLUSTRATIVE: small models on this computer (Qwen2.5-0.5B bids,
                                                            Qwen2.5-1.5B decides). NOT the paper's models; results will differ.

Example choice (fixed rule, in study order): the first annotator-written question where, at 2,000 words, the market is right and BM25,
LongLLMLingua and the question alone are wrong, the market keeps a clue paragraph and BM25 none (the paper's example rule), AND every
sentence the market buys at all three budgets has a non-zero saved density. The last condition is needed because bids were saved
rounded to 6 decimals (63% of saved bids round to 0); without it a recomputed selection could differ from the one the decision model
saw. (The paper's example, 118-h6, fails it: only 2 of its 151 chunks have a non-zero saved bid.)

The deterministic mode runs no language model. It needs the novel's text once: three public DetectiveQA files are downloaded at the
pinned revision and checked against data/detectiveqa_manifest.json (cached in data/demo_cache/, not in git). Without network it shows
the saved bids and decisions only."""
import argparse
import hashlib
import json
import pathlib
import sys
import textwrap
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maraabsp.experiments.feasibility_quality import LETTERS, chunks, keep_words  # noqa: E402
from maraabsp.experiments.mabsp_study import MAX_SHARE, bm25_scores  # noqa: E402
from maraabsp.experiments.mabsp_study2 import sentence_market  # noqa: E402
from maraabsp.experiments import mabsp_study5 as m5  # noqa: E402

QID, NOVEL = "142-h3", "142"
W = 100


def line(t=""):
    print(textwrap.fill(t, W, subsequent_indent="    ") if t else "")


def head(t):
    print("\n" + "=" * W + "\n" + t + "\n" + "=" * W)


def fetch_example(cache=ROOT / "data/demo_cache"):
    """The three manifest files for novel 118, downloaded once and SHA-256 checked. Returns the built item, or None offline."""
    man = json.load(open(ROOT / m5.MANIFEST))
    files = {}
    for path, sha in man["files"].items():
        if not (path.endswith(f"/{NOVEL}.json") or path.startswith(f"novel_data_en/{NOVEL}-")):
            continue
        f = cache / hashlib.sha256(path.encode()).hexdigest()[:16]
        try:
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                url = m5.DQA_URL.format(repo=man["repo"], rev=man["revision"], path=urllib.parse.quote(path))
                f.write_bytes(urllib.request.urlopen(url, timeout=120).read())
        except OSError as e:
            print(f"(could not download {path}: {e})")
            return None
        raw = f.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f"{path} does not match the registered SHA-256")
        files[path] = raw.decode()
    items = [x for x in m5.build_items(files)[0] if x["id"] == QID]
    return items[0] if items else None


def saved_row():
    for s in open(ROOT / "results/mabsp_study5/main_a.jsonl"):
        r = json.loads(s)
        if r["id"] == QID:
            return r
    raise RuntimeError("saved row not found")


def walk(x, bids, B, title):
    """Steps 1 to 5 for given bids. Returns (kept word positions, chunks)."""
    sents = x["sents"]
    cs = chunks(sents)
    head(f"STEP 1  Document and question ({title})")
    line(f"Novel {NOVEL}: {sum(len(s.split()) for s in sents):,} words, {len(sents):,} sentences.")
    line(f"Question: {x['question']}")
    for L, o in zip(LETTERS, x["options"]):
        line(f"   {L}: {o}")
    line(f"Correct answer: {LETTERS[x['y']]}  (the decision model never sees this)")

    head("STEP 2  Chunking: consecutive, sentence-aligned chunks of at most 400 words, one agent each")
    sizes = [sum(len(sents[i].split()) for i in c) for c in cs]
    line(f"{len(cs)} chunks (agents); words per chunk: min {min(sizes)}, median {sorted(sizes)[len(sizes) // 2]}, max {max(sizes)}.")
    line(f"Each chunk may sell at most K_c = {MAX_SHARE} x its words (the cap).")

    head("STEP 3  Agent bids: b_c = P(YES) / (P(YES) + P(NO)) for 'does this chunk help answer the question?'")
    top = sorted(range(len(cs)), key=lambda c: -bids[c])[:5]
    for c in top:
        first = sents[cs[c][0]]
        line(f"chunk {c:4d}  bid {bids[c]:.4g}  starts: \"{first[:70]}{'...' if len(first) > 70 else ''}\"")
    line(f"Bids above 0.5: {sum(b > 0.5 for b in bids)} of {len(bids)} chunks.")

    head("STEP 4  Sentence relevance r_i = BM25(sentence; question + options) and density d_i = b_c(i) x r_i")
    rel = bm25_scores(sents, x["qtext"])
    cof = {i: ci for ci, c in enumerate(cs) for i in c}
    dens = sorted(range(len(sents)), key=lambda i: -bids[cof[i]] * rel[i])[:5]
    for i in dens:
        line(f"sentence {i:5d} (chunk {cof[i]}): bid {bids[cof[i]]:.4g} x BM25 {rel[i]:.2f} = density {bids[cof[i]] * rel[i]:.4g}  "
             f"\"{sents[i][:60]}...\"")

    head(f"STEP 5  Market allocation: buy sentences in decreasing density while they fit the budget B = {B:,} words and the chunk cap")
    kept, price = sentence_market(sents, cs, bids, rel, B)
    used = len(kept)
    sel = sorted({i for i, _ in kept})
    per = {}
    for i in sel:
        per[cof[i]] = per.get(cof[i], 0) + len(sents[i].split())
    capped = sum(per[c] >= 0.9 * MAX_SHARE * sizes[c] for c in per)
    line(f"Bought {len(sel)} sentences, {used:,} words (budget {B:,}: {'respected' if used <= B else 'EXCEEDED'}), "
         f"from {len(per)} of {len(cs)} chunks; {capped} chunks used at least 90% of their cap. Last density bought (price): {price:.4g}.")
    c, a = m5.clue_cover(x, kept)
    line(f"Gold clue paragraphs kept (at least half their words): {c} of {len(x['clues'])}.  (Gold labels are used only for this report.)")
    return kept, cs


def show_evidence(x, kept, n=600):
    head("STEP 6  Selected evidence, restored to document order (first words shown)")
    text = keep_words(x["sents"], kept)
    line(text[:n] + " ...")


def deterministic(B):
    row = saved_row()
    x = fetch_example()
    if x is None:
        head("OFFLINE: novel text unavailable. Saved results only.")
        line(f"{len(row['bids'])} chunk bids saved; market decision at {B}: {LETTERS[row['methods'][f'market@{B}']['pred']]}; "
             f"correct {LETTERS[row['y']]}.")
        return
    kept, cs = walk(x, row["bids"], B, "DETERMINISTIC: saved 3B bids from study 5")
    if len(row["bids"]) != len(cs):
        raise RuntimeError("saved bids do not match the chunks")
    sv = row["methods"][f"market@{B}"]
    c, a = m5.clue_cover(x, kept)
    ok = len(kept) == sv["kept"] and c == sv["clues_kept"] and a == sv["answer_kept"]
    line(f"Check against the saved study 5 run: words {len(kept):,} vs {sv['kept']:,}, clue paragraphs {c} vs {sv['clues_kept']}, "
         f"answer paragraph {a} vs {sv['answer_kept']} -> {'MATCH' if ok else 'DIFFERENT (the saved decision was made on the original selection)'}.")
    show_evidence(x, kept)
    head("STEP 7  Decision (SAVED output of Qwen2.5-14B in study 5; no model is run here)")
    M = row["methods"]
    for name, lab in (("market", "market (this evidence)"), ("bm25", "BM25 sentences"), ("dense_rerank", "dense retrieval + reranker"),
                      ("longllmlingua", "LongLLMLingua")):
        p = M[f"{name}@{B}"]["pred"]
        line(f"{lab:32s} -> {LETTERS[p]}  {'correct' if p == row['y'] else 'wrong'}")
    p = M["none"]["pred"]
    line(f"{'question only (no text)':32s} -> {LETTERS[p]}  {'correct' if p == row['y'] else 'wrong'}")
    line("One example illustrates the steps; it is not evidence of how often the market is right (see the paper's tables).")


def live(B, max_chunks):
    from maraabsp.decision.model import DecisionModel
    from maraabsp.experiments.mabsp_study import LABELS3
    x = fetch_example()
    if x is None:
        sys.exit("Live mode needs the novel text (network on first run).")
    if max_chunks:
        cs = chunks(x["sents"])[:max_chunks]
        n = cs[-1][-1] + 1
        x = {**x, "sents": x["sents"][:n], "para_of": x["para_of"][:n]}
        print(f"(--max-chunks {max_chunks}: only the first {n} sentences of the novel are used; the answer may not be in them)")
    head("LIVE, ILLUSTRATIVE: Qwen2.5-0.5B agents and Qwen2.5-1.5B decision model on this computer (not the paper's models)")
    agent = DecisionModel("Qwen/Qwen2.5-0.5B-Instruct", LABELS3, max_input_tokens=16000)
    st = m5.Study5(None, agent, None, None)
    t0 = time.time()
    bids, _ = st.p_units(x, chunks(x["sents"]))
    print(f"(bids took {time.time() - t0:.0f} s)")
    kept, _ = walk(x, bids, B, "LIVE: 0.5B bids computed now")
    show_evidence(x, kept)
    del agent
    head("STEP 7  Decision (LIVE: Qwen2.5-1.5B)")
    st.d = DecisionModel("Qwen/Qwen2.5-1.5B-Instruct", LABELS3, max_input_tokens=16000)
    pred, lp, _ = st.decide(x, keep_words(x["sents"], kept))
    line(f"decision -> {LETTERS[pred]} ({'correct' if pred == x['y'] else 'wrong'}); the paper's 14B model chose "
         f"{LETTERS[saved_row()['methods'][f'market@{B}']['pred']]} on the full novel with 3B bids.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=2000, choices=(2000, 4000, 8000))
    ap.add_argument("--live", action="store_true", help="run small models locally (illustrative)")
    ap.add_argument("--max-chunks", type=int, default=0, help="live mode: only the first N chunks (faster)")
    a = ap.parse_args()
    live(a.budget, a.max_chunks) if a.live else deterministic(a.budget)


if __name__ == "__main__":
    main()
