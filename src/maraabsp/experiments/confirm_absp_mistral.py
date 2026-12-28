"""REGISTERED checks H20/H21 (plans/H20_ABSP_MISTRAL.md, tag h20-registered): the sentence market vs the original ABSP with a
second-family decider (Mistral-Nemo-Instruct-2407). H20: DetectiveQA (study 5 Part A's 594 questions; both arms run here, the market
re-run from study 5's stored 3B bids). H21: InfiniteBench (study 4's 229 questions; ABSP run here, the market arm read from H19).

  python -m maraabsp.experiments.confirm_absp_mistral run [--debug]   -> results/h20_absp_mistral/{detectiveqa,infbench}.jsonl (resumes)
  python -m maraabsp.experiments.confirm_absp_mistral report          -> results/h20_absp_mistral/REPORT.md, summary.json"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from .baseline_absp import OUT as BA, Baseline, absp_select, load_sets
from .confirm_hybrid import boot
from .feasibility_quality import chunks, keep_words
from .mabsp_study import DEVICE, LABELS3, bm25_scores, git_rev
from .mabsp_study2 import sentence_market
from .mabsp_study4 import BUDGETS4, OUT as S4
from .mabsp_study5 import NEMO, NEMO_REV, OUT as S5, FoldedModel, append_rows

OUT = "results/h20_absp_mistral"
H19 = "results/h19_mistral"
SEED = 20261228
SETS = ("detectiveqa", "infbench")


class Run(Baseline):
    def item(self, x, dqa, bids=None):
        sents = x["sents"]
        sc, ntok, secs = self.scores(x)
        row = {"id": x["id"], "cluster": x["cluster"], "y": x["y"], "words": len(sc), "proxy_tokens": ntok, "methods": {}}
        if dqa:
            cs = chunks(sents)
            if len(bids) != len(cs):
                raise ValueError(f"{x['id']}: {len(bids)} stored bids for {len(cs)} chunks")
            bm = bm25_scores(sents, x["qtext"])
            row |= {"source": x["source"], "clues": len(x["clues"])}
        for B in BUDGETS4:
            sel = [("absp", absp_select(sents, sc, B))]
            if dqa:
                sel.append(("market_r", sentence_market(sents, cs, bids, bm, B)[0]))
            for name, kept in sel:
                if dqa:
                    self.st._record(row, x, name, B, kept)
                else:
                    assert len(kept) <= B
                    pred, lp, t = self.st.decide(x, keep_words(sents, kept))
                    row["methods"][f"{name}@{B}"] = {"pred": pred, "logp": lp, "decider_tokens": t, "kept": len(kept)}
        return row


def run(a, r=None, sets=None, bids=None, out=None):
    out = pathlib.Path(out or (OUT + "_debug" if a.debug else OUT))
    out.mkdir(parents=True, exist_ok=True)
    if sets is None:
        sets = load_sets(a.debug)
        if a.debug:
            bids = {x["id"]: list(np.random.default_rng(SEED).random(len(chunks(x["sents"])))) for x in sets["detectiveqa"]}
        else:
            bids = {q["id"]: q["bids"] for q in map(json.loads, open(pathlib.Path(S5) / "main_a.jsonl"))}
    meta = out / "meta.json"
    if not meta.exists():
        json.dump({"git": git_rev(), "start": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEVICE, "debug": a.debug,
                   "items": {k: len(v) for k, v in sets.items()}, "decider": f"{NEMO}@{NEMO_REV}", "budgets": BUDGETS4,
                   "absp": "distilbert/distilgpt2, window 480, normalized (published) scoring; GpuABSP.plain",
                   "plan": "plans/H20_ABSP_MISTRAL.md (tag h20-registered)"}, open(meta, "w"), indent=1)
    if r is None:
        from .mabsp_study import GpuABSP
        r = Run(FoldedModel(NEMO, LABELS3, max_input_tokens=16000, dtype=torch.bfloat16, revision=NEMO_REV,
                            tok_kwargs={"fix_mistral_regex": True}), GpuABSP())
    for name in SETS:
        xs = sorted(sets[name], key=lambda x: (x["cluster"], x["id"]))     # one novel at a time (ABSP scores cached per novel)
        dqa = name == "detectiveqa"
        append_rows(out / f"{name}.jsonl", xs, lambda x: r.item(x, dqa, bids[x["id"]] if dqa else None), name)
    m = json.load(open(meta))
    m["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    m["rows"] = {n: sum(1 for _ in open(out / f"{n}.jsonl")) for n in SETS}
    json.dump(m, open(meta, "w"), indent=1)
    (out / "done").write_text(m["end"] + "\n")


def holm(ps, alpha=0.05):
    order, ok, res = sorted(ps, key=ps.get), True, {}
    for k, n in enumerate(order):
        ok = ok and ps[n] < alpha / (len(ps) - k)
        res[n] = ok
    return res


def report(root=OUT, h19=H19, s4=S4, s5=S5, ba=BA):
    root = pathlib.Path(root)
    load = lambda p: {q["id"]: q for q in map(json.loads, open(p))}
    X = {n: load(root / f"{n}.jsonl") for n in SETS}
    MK = {"detectiveqa": X["detectiveqa"], "infbench": load(pathlib.Path(h19) / "main.jsonl")}
    QW = {"detectiveqa": load(pathlib.Path(ba) / "detectiveqa.jsonl"), "infbench": load(pathlib.Path(ba) / "infbench.jsonl")}
    QM = {"detectiveqa": load(pathlib.Path(s5) / "main_a.jsonl"), "infbench": load(pathlib.Path(s4) / "main.jsonl")}
    S, tests = {"seed": SEED, "plan": "plans/H20_ABSP_MISTRAL.md"}, {"detectiveqa": "H20", "infbench": "H21"}
    f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    for n in SETS:
        ids = [i for i in X[n] if i in MK[n]]
        cl = [X[n][i]["cluster"] for i in ids]
        arm = {"absp": X[n], "market_r": MK[n]}

        def acc(m, B=None):
            return [np.mean([arm[m][i]["methods"][f"{m}@{b}"]["pred"] == X[n][i]["y"] for b in ([B] if B else BUDGETS4)]) for i in ids]
        T = {"n": len(ids), "novels": len(set(cl)), "accuracy": {}, "diff": {}}
        for m in arm:
            T["accuracy"][m] = {**{str(B): 100 * float(np.mean(acc(m, B))) for B in BUDGETS4}, "pooled": 100 * float(np.mean(acc(m)))}
        e, lo, hi, p = boot(acc("market_r"), acc("absp"), cl, seed=SEED)
        T["test"] = {"name": tests[n], "est": 100 * e, "lo": 100 * lo, "hi": 100 * hi, "p": p}
        for B in BUDGETS4:
            T["diff"][str(B)] = [100 * v for v in boot(acc("market_r", B), acc("absp", B), cl, seed=SEED)[:3]]
        qm = "market"
        T["agreement_with_qwen"] = {
            "absp": float(np.mean([X[n][i]["methods"][f"absp@{b}"]["pred"] == QW[n][i]["methods"][f"absp@{b}"]["pred"]
                                   for i in ids if i in QW[n] for b in BUDGETS4])),
            "market_r": float(np.mean([MK[n][i]["methods"][f"market_r@{b}"]["pred"] == QM[n][i]["methods"][f"{qm}@{b}"]["pred"]
                                       for i in ids if i in QM[n] for b in BUDGETS4]))}
        if n == "detectiveqa":
            T["clue_recall"] = {m: {str(B): 100 * float(np.mean([X[n][i]["methods"][f"{m}@{B}"]["clues_kept"] / X[n][i]["clues"]
                                                                 for i in ids if X[n][i]["clues"]])) for B in BUDGETS4} for m in arm}
        S[n] = T
    sup = holm({S[n]["test"]["name"]: S[n]["test"]["p"] for n in SETS})
    for n in SETS:
        S[n]["test"]["supported"] = sup[S[n]["test"]["name"]]
    json.dump(S, open(root / "summary.json", "w"), indent=1)
    L = ["# Registered checks H20/H21: market vs the original ABSP with a Mistral-Nemo decider", "",
         "Generated by `confirm_absp_mistral.py` from the raw rows. Plan `plans/H20_ABSP_MISTRAL.md` (tag `h20-registered`, committed "
         "before any row). Market re-run from the stored Qwen2.5-3B bids; ABSP with the published scoring. H21's market arm is H19's rows. "
         f"One-sided 95% paired cluster bootstrap by novel (seed {SEED}), Holm over the two tests.", ""]
    for n, title in (("detectiveqa", "DetectiveQA"), ("infbench", "InfiniteBench")):
        T, t = S[n], S[n]["test"]
        L += [f"## {title}: {T['n']} questions, {T['novels']} novels", "",
              f"**{t['name']}: market − ABSP (pooled) = {f((t['est'], t['lo'], t['hi']))} points, one-sided p {'< 0.0001' if t['p'] < 1e-4 else '= ' + format(t['p'], '.4f')} -> "
              f"{'SUPPORTED' if t['supported'] else 'NOT SUPPORTED'} (Holm)**", "",
              "| Method | 2000 words | 4000 words | 8000 words | Pooled |", "|---|---|---|---|---|"]
        for m in ("market_r", "absp"):
            a = T["accuracy"][m]
            L.append(f"| {m} | {a['2000']:.1f} | {a['4000']:.1f} | {a['8000']:.1f} | {a['pooled']:.1f} |")
        L += ["", "Per budget (descriptive): " + "; ".join(f"@{B} {f(v)}" for B, v in T["diff"].items()),
              "Agreement with the Qwen 14B decisions: " + "; ".join(f"{m} {100 * v:.1f}%" for m, v in T["agreement_with_qwen"].items())]
        if n == "detectiveqa":
            L.append("Clue recall (%, 2000 / 4000 / 8000 words): " + "; ".join(
                f"{m} " + " / ".join(f"{v[str(B)]:.1f}" for B in BUDGETS4) for m, v in T["clue_recall"].items()))
        L.append("")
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
