"""python -m maraabsp.experiments.mabsp5_report [--dir results/mabsp_study5] -> DIR/report/{REPORT.md, summary.json}

Pre-registered analysis of plans/MA_ABSP_STUDY5.md, sections 5 to 7, from the raw rows only. Parts B and C are included when their
rows exist."""
import argparse
import json
import pathlib

import numpy as np

from .mabsp2_report import boot_p, holm
from .mabsp_report import Boot, fmt, load
from .mabsp_study4 import BUDGETS4
from .mabsp_study5 import EXTRACTIVE, METHODS_A, METHODS_B

SEED = 20261210
PRIMARY = {"H14": "bm25", "H15": "dense_rerank", "H16": "longllmlingua"}       # market minus each, one-sided
MECHANISM = {"M1": "llm_rerank", "M2": "bids_only", "M3": "market_nocap"}        # market minus each, two-sided
ALL_A = METHODS_A + ("longllmlingua",)
PARAMS = {"decider": 14.0, "agent": 3.0, "long": 7.0}


def correct(rows, key):
    return np.array([r["methods"][key]["pred"] == r["y"] for r in rows], float)


def pooled(rows, name):
    return np.mean([correct(rows, f"{name}@{b}") for b in BUDGETS4], axis=0)


def boot_p2(boot, x):
    """Two-sided bootstrap p: twice the smaller tail share, at most 1."""
    d = boot_p(boot, x)
    v = boot.w @ np.bincount(boot.c, weights=np.asarray(x, float), minlength=boot.m) / boot.n
    d["p"] = float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))
    return d


def clue_recall(rows, name):
    """Per question: mean over budgets of the share of its clue paragraphs kept (questions with at least one clue)."""
    rs = [r for r in rows if r["clues"]]
    return rs, np.array([np.mean([r["methods"][f"{name}@{b}"]["clues_kept"] / r["clues"] for b in BUDGETS4]) for r in rs])


def answer_kept(rows, name):
    rs = [r for r in rows if r["answer_para"]]
    return rs, np.array([np.mean([bool(r["methods"][f"{name}@{b}"]["answer_kept"]) for b in BUDGETS4]) for r in rs])


def acc_table(rows, boot, names):
    t = {"none": boot.mean(correct(rows, "none"))}
    for n in names:
        t[n] = boot.mean(pooled(rows, n))
        for b in BUDGETS4:
            t[f"{n}@{b}"] = boot.mean(correct(rows, f"{n}@{b}"))
    return t


def part_a(rows):
    boot = Boot([r["cluster"] for r in rows], seed=SEED)
    mk = pooled(rows, "market")
    S = {"questions": len(rows), "novels": boot.m, "accuracy": acc_table(rows, boot, ALL_A)}
    S["tests"] = holm({h: boot_p(boot, mk - pooled(rows, o)) for h, o in PRIMARY.items()})
    S["mechanism"] = holm({h: boot_p2(boot, mk - pooled(rows, o)) for h, o in MECHANISM.items()})
    S["per_budget"] = {f"market - {o} @{b}": boot.mean(correct(rows, f"market@{b}") - correct(rows, f"{o}@{b}"))
                       for o in list(PRIMARY.values()) + list(MECHANISM.values()) for b in BUDGETS4}
    ev = {}
    for n in sorted(EXTRACTIVE):
        rs, cr = clue_recall(rows, n)
        ra, ak = answer_kept(rows, n)
        ev[n] = {"clue_recall": Boot([r["cluster"] for r in rs], seed=SEED).mean(cr), "answer_kept": Boot([r["cluster"] for r in ra], seed=SEED).mean(ak)}
    rs, crm = clue_recall(rows, "market")
    bc = Boot([r["cluster"] for r in rs], seed=SEED)
    ev["market - bm25 (clue recall)"] = bc.mean(crm - clue_recall(rows, "bm25")[1])
    ev["market - dense_rerank (clue recall)"] = bc.mean(crm - clue_recall(rows, "dense_rerank")[1])
    bins = {"none": [], "part": [], "all": []}                   # market, every (question, budget) with clues
    for r in rs:
        for b in BUDGETS4:
            m = r["methods"][f"market@{b}"]
            bins["none" if m["clues_kept"] == 0 else "all" if m["clues_kept"] == r["clues"] else "part"].append(m["pred"] == r["y"])
    ev["market accuracy by clues kept"] = {k: {"n": len(v), "acc": float(np.mean(v)) if v else None} for k, v in bins.items()}
    S["evidence"] = ev
    S["by_source"] = {}
    for src in ("h", "a"):
        sub = [r for r in rows if r["source"] == src]
        if sub:
            bs = Boot([r["cluster"] for r in sub], seed=SEED)
            S["by_source"][src] = {"questions": len(sub), **{f"market - {o}": bs.mean(pooled(sub, "market") - pooled(sub, o)) for o in PRIMARY.values()}}
    wrong = [r for r, ok in zip(rows, correct(rows, "none")) if not ok]
    if wrong:
        bw = Boot([r["cluster"] for r in wrong], seed=SEED)
        S["none_wrong"] = {"questions": len(wrong), **{f"market - {o}": bw.mean(pooled(wrong, "market") - pooled(wrong, o))
                                                      for o in list(PRIMARY.values()) + list(MECHANISM.values())}}
    dec = {n: float(np.mean([np.mean([r["methods"][f"{n}@{b}"]["decider_tokens"] for b in BUDGETS4]) for r in rows])) for n in ALL_A}
    bid = float(np.mean([r["tokens"]["bids"] for r in rows]))
    rer = float(np.mean([r["tokens"].get("llm_rerank", 0) for r in rows]))
    S["cost"] = {"decider_tokens": dec, "bid_tokens": bid, "llm_rerank_tokens": rer, "words": float(np.mean([r["words"] for r in rows])),
                 "proxy_market": PARAMS["agent"] * bid + PARAMS["decider"] * dec["market"],
                 "proxy_llm_rerank": PARAMS["agent"] * rer + PARAMS["decider"] * dec["llm_rerank"],
                 "rerank_over_bid_tokens": rer / bid if bid else None}
    return S


def part_b(rows):
    boot = Boot([r["cluster"] for r in rows], seed=SEED)
    mk = pooled(rows, "market")
    return {"questions": len(rows), "novels": boot.m, "accuracy": acc_table(rows, boot, METHODS_B),
            "tests": holm({"H17": boot_p(boot, mk - pooled(rows, "bm25"))}),
            "secondary": {"market - dense_rerank": boot.mean(mk - pooled(rows, "dense_rerank"))}}


def part_c(root, a_rows):
    from .mabsp_study4 import OUT as S4
    S = {}
    s4 = {r["id"]: r for r in load(pathlib.Path(S4) / "main.jsonl")}
    s4coa = {r["id"]: r for r in load(pathlib.Path(S4) / "coa.jsonl")}
    c = load(root / "c_coa_s4.jsonl")
    if c:
        b = Boot([r["cluster"] for r in c], seed=SEED)
        coa = correct(c, "coa14")
        mk = pooled([s4[r["id"]] for r in c], "market")
        S["coa14_s4"] = {"questions": len(c), "coa14": b.mean(coa), "coa3b": b.mean(correct([s4coa[r["id"]] for r in c], "chain_of_agents")),
                         "market": b.mean(mk), "market - coa14": b.mean(mk - coa), "worker_tokens": float(np.mean([r["methods"]["coa14"]["agent_tokens"] for r in c]))}
    c = load(root / "c_coa_dqa.jsonl")
    if c and a_rows:
        b = Boot([r["cluster"] for r in c], seed=SEED)
        coa, mk = correct(c, "coa14"), pooled([a_rows[r["id"]] for r in c], "market")
        S["coa14_dqa"] = {"questions": len(c), "coa14": b.mean(coa), "market": b.mean(mk), "market - coa14": b.mean(mk - coa),
                          "worker_tokens": float(np.mean([r["methods"]["coa14"]["agent_tokens"] for r in c]))}
    c = load(root / "c_nocap_s4.jsonl")
    if c:
        b = Boot([r["cluster"] for r in c], seed=SEED)
        same = np.mean([r["methods"][f"market_r@{B}"]["pred"] == s4[r["id"]]["methods"][f"market@{B}"]["pred"] for r in c for B in BUDGETS4])
        S["nocap_s4 (exploratory)"] = {"questions": len(c), "market_r agrees with study 4 market": float(same),
                                       "market_nocap - market_r": b.mean(pooled(c, "market_nocap") - pooled(c, "market_r"))}
    c = load(root / "c_long.jsonl")
    if c:
        b = Boot([r["cluster"] for r in c], seed=SEED)
        full = correct(c, "full")
        S["long_7b1m"] = {"questions": len(c), "full": b.mean(full), "full_tokens": float(np.mean([r["methods"]["full"]["decider_tokens"] for r in c])),
                          **{n: b.mean(pooled(c, n)) for n in ("market", "bm25")},
                          **{f"{n}@{B}": b.mean(correct(c, f"{n}@{B}")) for n in ("market", "bm25") for B in BUDGETS4},
                          "market - full": b.mean(pooled(c, "market") - full)}
    return S


def report(S):
    L = ["# MA-ABSP study 5: report", "", f"Generated by `mabsp5_report.py` from the raw rows. Plan: `plans/MA_ABSP_STUDY5.md`. 95% paired cluster bootstrap by novel (seed {SEED}).", ""]
    if "a" in S:
        A = S["a"]
        L += [f"## Part A: DetectiveQA, {A['questions']} questions on {A['novels']} novels (Qwen2.5-14B decider, 3B agents)", "",
              "### Primary tests (Holm over H14 to H16, one-sided)", ""]
        L += [f"- **{h}: market minus {PRIMARY[h]}:** {fmt(t)}, p = {t['p']:.4f} -> **{'SUPPORTED' if t['supported'] else 'not supported'}**" for h, t in A["tests"].items()]
        L += ["", "### Mechanism tests (Holm over M1 to M3, two-sided)", ""]
        L += [f"- **{h}: market minus {MECHANISM[h]}:** {fmt(t)}, p = {t['p']:.4f} -> **{'difference' if t['supported'] else 'no reliable difference'}**" for h, t in A["mechanism"].items()]
        L += ["", "### Accuracy (%)", "", "| Method | " + " | ".join(f"{b} words" for b in BUDGETS4) + " | Pooled |", "|---|---|---|---|---|"]
        for n in ALL_A:
            a = A["accuracy"]
            L.append(f"| {n} | " + " | ".join(f"{100 * a[f'{n}@{b}']['est']:.1f}" for b in BUDGETS4) + f" | {100 * a[n]['est']:.1f} [{100 * a[n]['lo']:.1f}, {100 * a[n]['hi']:.1f}] |")
        L += [f"| none (question only) | | | | {100 * A['accuracy']['none']['est']:.1f} |", "", "### Evidence kept (secondary)", ""]
        for n, v in A["evidence"].items():
            if isinstance(v, dict) and "clue_recall" in v:
                L.append(f"- {n}: clue recall {100 * v['clue_recall']['est']:.1f}%, answer paragraph kept {100 * v['answer_kept']['est']:.1f}%")
        L += [f"- {k}: {fmt(v)}" for k, v in A["evidence"].items() if k.startswith("market -")]
        L += [f"- market accuracy when {k} of the clues are kept: " + (f"{100 * v['acc']:.1f}% (n = {v['n']})" if v["acc"] is not None else "n = 0")
              for k, v in A["evidence"]["market accuracy by clues kept"].items()]
        L += ["", "### Other secondary", ""] + [f"- {k}: {fmt(v)}" for k, v in A["per_budget"].items()]
        for src, v in A["by_source"].items():
            L.append(f"- {'annotator-written' if src == 'h' else 'AI-assisted'} ({v['questions']} q): " + "; ".join(f"{k} {fmt(d)}" for k, d in v.items() if k != "questions"))
        if "none_wrong" in A:
            L.append(f"- on the {A['none_wrong']['questions']} questions the decider gets wrong without text: " + "; ".join(f"{k} {fmt(d)}" for k, d in A["none_wrong"].items() if k != "questions"))
        c = A["cost"]
        L.append(f"- cost: bid tokens {c['bid_tokens']:.0f}, llm_rerank tokens {c['llm_rerank_tokens']:.0f} ({c['rerank_over_bid_tokens']:.2f}x), "
                 f"proxy market {c['proxy_market']:.0f}, proxy llm_rerank {c['proxy_llm_rerank']:.0f}")
    if "lll_resume" in S:
        r = S["lll_resume"]
        L.append(f"- amendment 1: LongLLMLingua recompressed {r['questions']} questions on the restart; {r['identical']} of {r['pairs']} "
                 "(question, budget) texts are identical to the first session's")
    if "b" in S:
        B = S["b"]
        t = B["tests"]["H17"]
        L += ["", f"## Part B: second model family ({B['questions']} questions)", "",
              f"- **H17: market minus bm25 (Mistral-Nemo decider, Phi-3.5-mini agents):** {fmt(t)}, p = {t['p']:.4f} -> **{'SUPPORTED' if t['supported'] else 'not supported'}**",
              f"- market minus dense_rerank: {fmt(B['secondary']['market - dense_rerank'])}",
              "- accuracy (pooled): " + ", ".join(f"{n} {100 * B['accuracy'][n]['est']:.1f}" for n in METHODS_B) + f", none {100 * B['accuracy']['none']['est']:.1f}"]
    if S.get("c"):
        L += ["", "## Part C (no claims)", ""] + [f"- {k}: " + "; ".join(f"{kk} {fmt(vv) if isinstance(vv, dict) else round(vv, 3)}" for kk, vv in v.items()) for k, v in S["c"].items()]
    return "\n".join(L) + "\n"


def lll_reproducibility(root):
    """Amendment 1 (descriptive): on the restart, LongLLMLingua recompressed only the missing questions. Compare those texts' hashes
    with the first session's, which compressed every question. Rows after the restart use the restart's texts."""
    first = {(r["id"], r["B"]): r["sha256"] for r in load(root / "lll.jsonl")}
    again = {(r["id"], r["B"]): r["sha256"] for r in load(root / "lll_resume.jsonl")}
    return {"pairs": len(again), "identical": sum(first.get(k) == h for k, h in again.items()),
            "questions": len({k[0] for k in again})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/mabsp_study5")
    root = pathlib.Path(ap.parse_args().dir)
    out = root / "report"
    out.mkdir(exist_ok=True)
    a_rows, b_rows = load(root / "main_a.jsonl"), load(root / "main_b.jsonl")
    S = {"meta": {p: json.load(open(root / f"meta_{p}.json")) for p in "abc" if (root / f"meta_{p}.json").exists()}}
    if a_rows:
        S["a"] = part_a(a_rows)
    if b_rows:
        S["b"] = part_b(b_rows)
    S["c"] = part_c(root, {r["id"]: r for r in a_rows})
    if (root / "lll_resume.jsonl").exists():
        S["lll_resume"] = lll_reproducibility(root)
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    (out / "REPORT.md").write_text(report(S))
    print(report(S))


if __name__ == "__main__":
    main()
