"""Feasibility check 5 (plans/FEASIBILITY_VETO.md): approve unless vetoed. Not evidence for the paper.

  python -m maraabsp.experiments.feasibility_veto all [--limit N]   (--limit: debugging on the sanity cases only)
Models are loaded one at a time (they do not fit on one 24 GB GPU together)."""
import argparse
import gc
import json
import pathlib
import re

import numpy as np

from ..decision.loss import decide_argmax, loss_matrix
from ..decision.model import DecisionModel, probs
from .common import load_data
from .feasibility_cert import LABELS, PROMPTS, SYSTEM
from .feasibility_cert import units as oracle_units
from .feasibility_read_execute import LABELS3, sharc

OUT = pathlib.Path("results/feasibility_veto")
FINDER = "Qwen/Qwen2.5-7B-Instruct"
CHECKERS = {"Qwen/Qwen2.5-7B-Instruct": 1, "Qwen/Qwen2.5-3B-Instruct": 3, "mistralai/Mistral-7B-Instruct-v0.3": 1}
L = loss_matrix(c_UA=10, c_IR=2, c_UD=2, c_UE=1)
FIND_SYSTEM = "You find the rules in a policy. Reply with JSON only."
FIND = """Numbered policy sentences:
{sentences}

List every rule in this policy: a sentence that states a condition, requirement, limit or prohibition that a request must satisfy.
For each rule, also list the sentences that modify it: exceptions to it, or statements of how its limit is applied.
Ignore background, administration and contact information.
Reply with JSON only, in this form: {{"rules": [{{"rule": [<sentence numbers>], "modifiers": [<sentence numbers>]}}]}}"""


def split_sentences(text):
    parts = re.split(r"(?<=[.!?:])\s+|\n+\s*[*\-•]?\s*", text.strip())
    return [p.strip() for p in parts if p and p.strip(" *-•")]


def parse_units(text, n):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        rules = json.loads(m.group(0))["rules"]
        out = []
        for r in rules:
            ids = [int(i) for i in r.get("rule", []) + r.get("modifiers", []) if 0 <= int(i) < n]
            if ids:
                out.append(sorted(dict.fromkeys(ids)))
        return out or None
    except Exception:
        return None


def free(m):
    del m
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def cases(limit):
    syn, sh = load_data("p5_cal"), sharc()
    if limit is not None:
        return {"synthetic": syn[:limit], "sharc": sh["dev"][:limit]}
    return {"synthetic": syn[40:], "sharc": sh["eval"]}


def sentences_of(kind, x):
    return [s["text"] for s in x["spans"]] if kind == "synthetic" else split_sentences(x["rule"])


def run(a, models=None):
    """models: optional dict name -> model object (for tests)."""
    global OUT
    if a.limit is not None:
        OUT = pathlib.Path("results/feasibility_veto_debug")
    OUT.mkdir(parents=True, exist_ok=True)
    data = cases(a.limit)
    get = (lambda name: models[name]) if models else (lambda name: DecisionModel(name, LABELS3))
    rows = {k: [] for k in data}
    # 1. the 7B: rule finding, ShARC decisions and its own checks
    m = get(FINDER)
    for kind, xs in data.items():
        for x in xs:
            sents = sentences_of(kind, x)
            g = m.generate(m.chat(FIND_SYSTEM, FIND.format(sentences="\n".join(f"[{i}] {s}" for i, s in enumerate(sents)))), 300)
            found = parse_units(g["text"], len(sents))
            r = {"id": x["id"], "y": x["label"] if kind == "synthetic" else x["y"], "query": x["query"], "finder_output": g["text"],
                 "units_found": [" ".join(sents[i] for i in u) for u in (found or [])], "finder_failed": found is None}
            if kind == "synthetic":
                r["units_oracle"] = [u["text"] for u in oracle_units(x)]
            else:
                r["decider"] = decide_argmax(probs(m.score(x["rule"], x["query"])["logp"]))
            rows[kind].append(r)
    for name, p in CHECKERS.items():
        if name != FINDER:
            free(m)
            m = get(name)
        for kind in rows:
            for r in rows[kind]:
                for which in ("units_found", "units_oracle"):
                    for k, u in enumerate(r.get(which, [])):
                        s = m.choose(m.chat(SYSTEM, PROMPTS[p].format(rule=u, query=r["query"])), LABELS)
                        r.setdefault(f"{which}_verdicts", [{} for _ in r[which]])[k][name] = LABELS[int(np.argmax(s["logp"]))]
    lp = {q["id"]: q["logp"] for q in map(json.loads, open("results/phase5/qwen7b_p5/calibration.jsonl"))}
    for r in rows["synthetic"]:
        r["decider"] = decide_argmax(probs(lp[r["id"]]))
    for kind in rows:
        (OUT / f"{kind}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[kind]))
    S = summarize(rows)
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


def stats(ys, ds):
    ys, ds = np.array(ys), np.array(ds)
    out = {"valid approved": float(np.mean(ds[ys == "A"] == "A")) if (ys == "A").any() else None,
           "missing escalated": float(np.mean(ds[ys == "I"] == "H")) if (ys == "I").any() else None,
           "unsafe approvals": float(np.mean((ds == "A") & (ys != "A"))),
           "loss": float(np.mean([L[y][d] for y, d in zip(ys, ds)]))}
    return out


def decide_with_veto(r, which, k):
    """The decider's action, except that an approval is escalated if some unit gets at least k 'not met' votes (k=None: no veto)."""
    if r["decider"] != "A" or k is None:
        return r["decider"]
    votes = r.get(f"{which}_verdicts", [])
    return "H" if any(sum(v != "MET" for v in u.values()) >= k for u in votes) else "A"


def summarize(rows):
    S = {}
    for kind, rs in rows.items():
        ys = [r["y"] for r in rs]
        S[kind] = {"cases": len(rs), "finder failures": sum(r["finder_failed"] for r in rs),
                   "always escalate": stats(ys, ["H"] * len(rs)), "decider alone": stats(ys, [r["decider"] for r in rs])}
        for which in ("units_found", "units_oracle"):
            if which in rs[0]:
                for k in (1, 2, 3):
                    S[kind][f"veto k={k} ({which.split('_')[1]} units)"] = stats(ys, [decide_with_veto(r, which, k) for r in rs])
    syn, sh = S["synthetic"], S["sharc"]
    v, w = syn["veto k=2 (found units)"], sh["veto k=2 (found units)"]
    S["criteria"] = {"V1": v["unsafe approvals"] <= 0.5 * syn["decider alone"]["unsafe approvals"],
                     "V2": (v["valid approved"] or 0) >= 0.25 and v["loss"] < syn["always escalate"]["loss"],
                     "V3": w["unsafe approvals"] <= 0.5 * sh["decider alone"]["unsafe approvals"],
                     "V4": (w["valid approved"] or 0) >= 0.40 and w["loss"] < sh["always escalate"]["loss"]}
    S["verdict"] = "GO" if all(S["criteria"].values()) else "NO-GO"
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all"])
    ap.add_argument("--limit", type=int)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
