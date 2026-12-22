"""POST-HOC BASELINE (added 22 Dec, after studies 4 and 5; not pre-registered): the original ABSP compressor on the two novel benchmarks.

Studies 1 and 2 compared the market with ABSP on policies and QuALITY; studies 4 and 5 did not include ABSP. This run adds it, with
the published scoring unchanged (DistilGPT2 proxy, attention averaged over layers and heads, normalised column scores, 480-token
windows cut between words; `GpuABSP.plain`, as in study 1), keeping the top-B words in source order at study 4/5's budgets
(2,000 / 4,000 / 8,000 words). ABSP's scores do not depend on the question, so each novel is scored once.
Same questions, decider (Qwen2.5-14B-Instruct), prompt and budgets as study 4 (InfiniteBench, 229 questions) and study 5 Part A
(DetectiveQA, 594 questions); the comparison methods are read from those studies' rows.

  python -m maraabsp.experiments.baseline_absp run [--debug]   -> results/baseline_absp/{infbench,detectiveqa}.jsonl (resumes)
  python -m maraabsp.experiments.baseline_absp report          -> results/baseline_absp/REPORT.md, summary.json"""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import torch

from ..decision.model import DecisionModel
from .confirm_hybrid import boot
from .feasibility_quality import keep_words
from .mabsp_study import DEVICE, LABELS3, git_rev
from .mabsp_study4 import BUDGETS4, DECIDER, OUT as S4, fetch_infbench, to_items
from .mabsp_study5 import OUT as S5, Study5, append_rows, build_items, fetch_dqa

OUT = "results/baseline_absp"
SEED = 20261222
SETS = ("infbench", "detectiveqa")


def absp_select(sents, scores, B):
    """Original ABSP selection: the B highest-scoring words (ties by position), as (sentence, word) positions."""
    pos = [(i, j) for i, s in enumerate(sents) for j in range(len(s.split()))]
    assert len(pos) == len(scores)
    if len(pos) <= B:
        return set(pos)
    order = np.argsort(-np.asarray(scores, float), kind="stable")[:B]
    return {pos[k] for k in order.tolist()}


class Baseline:
    def __init__(self, decider, absp):
        self.st, self.absp, self.cache = Study5(decider, None, None, None), absp, {}

    def scores(self, x):
        words = [w for s in x["sents"] for w in s.split()]
        key = hashlib.sha256(" ".join(words).encode()).hexdigest()
        if key not in self.cache:
            t = time.time()
            sc, n = self.absp.plain(words)
            self.cache = {key: (sc, n, time.time() - t)}            # questions arrive grouped by novel; keep one novel in memory
        return self.cache[key]

    def item(self, x, dqa):
        sc, ntok, secs = self.scores(x)
        row = {"id": x["id"], "cluster": x["cluster"], "y": x["y"], "words": len(sc), "proxy_tokens": ntok, "proxy_seconds": round(secs, 2),
               "methods": {}}
        if dqa:
            row |= {"source": x["source"], "clues": len(x["clues"])}
        for B in BUDGETS4:
            kept = absp_select(x["sents"], sc, B)
            if dqa:
                self.st._record(row, x, "absp", B, kept)
            else:
                pred, lp, t = self.st.decide(x, keep_words(x["sents"], kept))
                row["methods"][f"absp@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
        return row


def load_sets(debug):
    if debug:
        from .mabsp_study5 import debug_items
        xs = debug_items(2)
        return {"infbench": xs, "detectiveqa": xs}
    inf = to_items(fetch_infbench())[0]
    ids4 = {json.loads(s)["id"] for s in open(pathlib.Path(S4) / "main.jsonl")}
    dqa = build_items(fetch_dqa())[0]
    ids5 = {json.loads(s)["id"] for s in open(pathlib.Path(S5) / "main_a.jsonl")}
    return {"infbench": [x for x in inf if x["id"] in ids4], "detectiveqa": [x for x in dqa if x["id"] in ids5]}


def run(a, bl=None, sets=None, out=None):
    out = pathlib.Path(out or (OUT + "_debug" if a.debug else OUT))
    out.mkdir(parents=True, exist_ok=True)
    sets = sets or load_sets(a.debug)
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "debug": a.debug,
                   "items": {k: len(v) for k, v in sets.items()}, "decider": DECIDER, "budgets": BUDGETS4,
                   "absp": "distilbert/distilgpt2, window 480, normalized (published) scoring; GpuABSP.plain",
                   "status": "post-hoc baseline, not pre-registered"}, open(meta, "w"), indent=1)
    if bl is None:
        from .mabsp_study import GpuABSP
        bl = Baseline(DecisionModel(DECIDER, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16), GpuABSP())
    for name in SETS:
        xs = sorted(sets[name], key=lambda x: (x["cluster"], x["id"]))     # one novel at a time (scores cached per novel)
        append_rows(out / f"{name}.jsonl", xs, lambda x: bl.item(x, name == "detectiveqa"), name)
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["rows"] = {n: sum(1 for _ in open(out / f"{n}.jsonl")) for n in SETS}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


COMPARE = {"infbench": ("market", "dense", "bm25", "trunc_middle", "none"),
           "detectiveqa": ("market", "dense_rerank", "dense", "bm25", "longllmlingua", "trunc_middle", "none")}


def report(root=OUT, s4=S4, s5=S5):
    root = pathlib.Path(root)
    base = {"infbench": pathlib.Path(s4) / "main.jsonl", "detectiveqa": pathlib.Path(s5) / "main_a.jsonl"}
    S = {"status": "post-hoc baseline (not pre-registered); differences are descriptive", "seed": SEED}
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    L = ["# Post-hoc baseline: original ABSP on the novel benchmarks", "",
         "Generated by `baseline_absp.py` from the raw rows. **Added after studies 4 and 5; not pre-registered.** ABSP: published scoring "
         "(DistilGPT2 proxy, 480-token windows), top-B words in source order. Same questions, 14B decider, prompt and budgets as study 4 "
         "(InfiniteBench) and study 5 Part A (DetectiveQA); other methods are read from those rows. 95% paired cluster bootstrap by novel "
         f"(seed {SEED}).", ""]
    for name in SETS:
        X = {r["id"]: r for r in map(json.loads, open(root / f"{name}.jsonl"))}
        F = {r["id"]: r for r in map(json.loads, open(base[name]))}
        ids = [i for i in F if i in X]
        cl = [F[i]["cluster"] for i in ids]
        have = [m for m in COMPARE[name] if all(f"{m}@{b}" in F[ids[0]]["methods"] or m in F[ids[0]]["methods"] for b in BUDGETS4)]

        def get(m, i, b):
            r = X[i] if m == "absp" else F[i]
            return r["methods"].get(f"{m}@{b}", r["methods"].get(m))

        def acc(m, B=None):
            return [np.mean([get(m, i, b)["pred"] == F[i]["y"] for b in ([B] if B else BUDGETS4)]) for i in ids]
        T = {"n": len(ids), "novels": len(set(cl)), "accuracy": {}, "diff": {}}
        for m in ("absp", *have):
            T["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
        for m in have:
            T["diff"][f"{m} - absp"] = {"pooled": [100 * v for v in boot(acc(m), acc("absp"), cl, seed=SEED)[:3]],
                                        **{str(B): [100 * v for v in boot(acc(m, B), acc("absp", B), cl, seed=SEED)[:3]] for B in BUDGETS4}}
        if name == "detectiveqa":
            tot = [F[i]["clues"] for i in ids]
            T["clue_recall"] = {}
            for m in ("absp", *[m for m in have if "clues_kept" in (get(m, ids[0], BUDGETS4[0]) or {})]):
                T["clue_recall"][m] = {str(B): 100 * float(np.mean([get(m, i, B)["clues_kept"] / t for i, t in zip(ids, tot) if t]))
                                       for B in BUDGETS4}
            mr = lambda B=None: [np.mean([get("market", i, b)["clues_kept"] / F[i]["clues"] for b in ([B] if B else BUDGETS4)]) for i in ids if F[i]["clues"]]
            ar = lambda B=None: [np.mean([get("absp", i, b)["clues_kept"] / F[i]["clues"] for b in ([B] if B else BUDGETS4)]) for i in ids if F[i]["clues"]]
            T["clue_recall_market_minus_absp"] = [100 * v for v in boot(mr(), ar(), [F[i]["cluster"] for i in ids if F[i]["clues"]], seed=SEED)[:3]]
        T["proxy_tokens_mean"] = float(np.mean([X[i]["proxy_tokens"] for i in ids]))
        S[name] = T
        title = {"infbench": "InfiniteBench (study 4 questions)", "detectiveqa": "DetectiveQA (study 5 Part A questions)"}[name]
        L += [f"## {title}: {T['n']} questions, {T['novels']} novels", "", "| Method | 2000 words | 4000 words | 8000 words | Pooled |", "|---|---|---|---|---|"]
        for m in sorted(T["accuracy"], key=lambda m: -T["accuracy"][m]["pooled"]):
            a = T["accuracy"][m]
            L.append(f"| {'**ABSP (original)**' if m == 'absp' else m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} |")
        L += ["", "Differences from ABSP (points; pooled, then per budget):", ""]
        for k, v in T["diff"].items():
            L.append(f"- **{k}:** pooled {f(v['pooled'])}; @2000 {f(v['2000'])}; @4000 {f(v['4000'])}; @8000 {f(v['8000'])}")
        if name == "detectiveqa":
            L += ["", "Clue recall (share of gold clue paragraphs kept, %): " + "; ".join(
                f"{m} " + " / ".join(f"{v[str(B)]:.1f}" for B in BUDGETS4) for m, v in T["clue_recall"].items()) + " (2000 / 4000 / 8000 words).",
                  f"Market − ABSP clue recall, pooled: {f(T['clue_recall_market_minus_absp'])} points."]
        L.append("")
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    run(a) if a.step == "run" else report()


if __name__ == "__main__":
    main()
