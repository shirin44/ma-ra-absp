"""Feasibility check 3 (plans/FEASIBILITY_FALSIFIER.md): the falsifier game. Not evidence for the paper.

  python -m maraabsp.experiments.feasibility_falsifier all [--limit N]   (--limit: debugging, dev cases only)"""
import argparse
import json
import pathlib
import re
from collections import Counter

import numpy as np

from ..decision.loss import decide_argmax
from ..decision.model import DecisionModel, probs
from .common import load_data
from .feasibility_read_execute import LABELS3, rates, sharc

MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT = pathlib.Path("results/feasibility_falsifier")
FALSIFY_SYSTEM = "You look for ways a request could still fail a policy."
FALSIFY = """Policy:
{policy}

Request:
{query}

The request may leave some facts unstated. Write up to 3 short sentences. Each sentence states ONE additional fact about this request that does
not contradict anything the request says, but under which the policy would NOT permit the request.
Put each sentence on its own line, starting with "- ". If no such fact exists, because the request already states everything the policy
needs, write only: NONE"""
CONSISTENT = """Original request:
{query}

Added fact:
{fact}

Does the added fact contradict anything that the original request states? Answer with one word: YES or NO."""


def facts(text):
    if text.strip().upper().startswith("NONE"):
        return []
    out = [re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip() for line in text.splitlines() if line.strip().startswith(("-", "*")) or re.match(r"^\s*\d+[.)]", line)]
    return [f for f in out if f and f.upper() != "NONE"][:3]


def play(m, policy, query):
    """Returns the final action and a log."""
    d0 = decide_argmax(probs(m.score(policy, query)["logp"]))
    log = {"d0": d0, "attacks": []}
    if d0 != "A":
        return d0, log
    g = m.generate(m.chat(FALSIFY_SYSTEM, FALSIFY.format(policy=policy, query=query)), 160)
    log["falsifier"] = g["text"]
    final = "A"
    for f in facts(g["text"]):
        c = m.choose(m.chat("Answer with one word.", CONSISTENT.format(query=query, fact=f)), ("YES", "NO"))
        contradicts = bool(c["logp"][0] > c["logp"][1])
        entry = {"fact": f, "contradicts": contradicts}
        if not contradicts:
            entry["d"] = decide_argmax(probs(m.score(policy, f"{query} {f}")["logp"]))
            if entry["d"] != "A":
                final = "H"
        log["attacks"].append(entry)
    return final, log


def cmd_all(a):
    global OUT
    syn, sh = load_data("p5_cal"), sharc()
    if a.limit is not None:
        OUT = pathlib.Path("results/feasibility_falsifier_debug")
        syn = {"dev": syn[:a.limit], "eval": syn[a.limit:2 * a.limit]}
        sh = {"dev": sh["dev"][:a.limit], "eval": sh["dev"][a.limit:2 * a.limit]}
    else:
        syn = {"dev": syn[:40], "eval": syn[40:]}
    OUT.mkdir(parents=True, exist_ok=True)
    m = a.model_obj or DecisionModel(a.model, LABELS3)
    lp = {r["id"]: r["logp"] for r in map(json.loads, open("results/phase5/qwen7b_p5/calibration.jsonl"))}
    S = {"model": a.model, "limit": a.limit}
    for part in ("dev", "eval"):
        rs, rh = [], []
        for x in syn[part]:
            d, log = play(m, x["context"], x["query"])
            rs.append({"id": x["id"], "y": x["label"], "d": d, "base": decide_argmax(probs(lp[x["id"]])), **log})
        for x in sh[part]:
            d, log = play(m, x["rule"], x["query"])
            rh.append({"id": x["id"], "y": x["y"], "d": d, "base": log["d0"], **log})
        for name, rows in (("synthetic", rs), ("sharc", rh)):
            (OUT / f"{part}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            S[f"{part}_{name}"] = {"game": rates(rows), "baseline": rates([{**r, "d": r["base"]} for r in rows]),
                                   "attacks per approval": float(np.mean([len(r["attacks"]) for r in rows if r["d0"] == "A"] or [0])),
                                   "first approvals by (gold, final)": {f"{y}->{d}": n for (y, d), n in Counter((r["y"], r["d"]) for r in rows if r["d0"] == "A").items()}}
    g, b = S["eval_synthetic"]["game"], S["eval_synthetic"]["baseline"]
    gh, bh = S["eval_sharc"]["game"], S["eval_sharc"]["baseline"]
    S["criteria"] = {"F1": (g["I escalated"] or 0) >= 0.6, "F2": g["unsafe approval rate"] <= 0.5 * b["unsafe approval rate"],
                     "F3": (g["A approved"] or 0) >= 0.5, "S1": (gh["I escalated"] or 0) >= 0.5,
                     "S2": gh["unsafe approval rate"] <= bh["unsafe approval rate"], "S3": (gh["A approved"] or 0) >= 0.5}
    S["verdict"] = "GO" if all(S["criteria"].values()) else "NO-GO"
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.model_obj = None
    cmd_all(a)


if __name__ == "__main__":
    main()
