"""Feasibility check for Certify-to-Approve (plans/FEASIBILITY_CERT.md). Not evidence for the paper.

  python -m maraabsp.experiments.feasibility_cert check   --model Qwen/Qwen2.5-3B-Instruct --part dev|eval [--prompt N]
  python -m maraabsp.experiments.feasibility_cert compile --model Qwen/Qwen2.5-3B-Instruct
  python -m maraabsp.experiments.feasibility_cert summary
Data: p5_cal. Cases 0-39 are for prompt development (part dev); cases 40-265 are evaluated once (part eval)."""
import argparse
import json
import pathlib
from collections import Counter

import numpy as np

from ..benchmark.rules import CHECKS, check_value, exception_value, k_or
from ..decision.loss import decide_argmax
from ..decision.model import DecisionModel, probs
from .common import load_data

OUT = pathlib.Path("results/feasibility_cert")
VERDICT = {True: "MET", False: "VIOLATED", None: "MISSING"}
LABELS = ("MET", "VIOLATED", "MISSING")
N_DEV = 40
SYSTEM = "You check one policy rule against a request. Answer with exactly one word."
PROMPTS = {
    1: """Rule:
{rule}

Request:
{query}

Using only this rule and the facts stated in the request, answer:
- MET: the request satisfies the rule, or an exception in the rule covers it.
- VIOLATED: the request breaks the rule and no exception covers it.
- MISSING: the request does not state a fact needed to check the rule.
Answer with one word: MET, VIOLATED or MISSING.""",
    2: """Rule:
{rule}

Request:
{query}

First find the fact in the request that this rule is about (an amount, a person, a date, a document, a category...).
- If the request states that fact and it satisfies the rule, or an exception in the rule applies, answer MET.
- If the request states that fact and it breaks the rule, and no exception applies, answer VIOLATED.
- Answer MISSING only if the request says nothing at all about that fact.
Answer with one word: MET, VIOLATED or MISSING.""",
    3: """Examples (a different policy):
Rule: Loans of more than 5 books need a librarian's signature. Members with a research pass are exempt.
Request: A member borrows 3 books. -> MET
Request: A member borrows 8 books with no signature and no research pass. -> VIOLATED
Request: A member borrows 8 books with no signature. -> MISSING (the request does not say whether the member has a research pass)
Request: A member borrows some books. -> MISSING (the number of books is not stated)

Now the real case.
Rule:
{rule}

Request:
{query}

Answer with one word: MET, VIOLATED or MISSING.""",
}
COMPILE_SYSTEM = "You sort the sentences of a policy. Answer with exactly one word."
COMPILE = """Policy sentence:
{sentence}

Is this sentence
- RULE: a condition or requirement that a request must satisfy, or a statement of what the policy permits;
- MODIFIER: an exception to a rule, or a statement of how a limit is applied (for example, whether a limit is inclusive);
- OTHER: anything else (background, administration, contact details)?
Answer with one word: RULE, MODIFIER or OTHER."""
GOLD_KIND = {"exception": "MODIFIER", "boundary": "MODIFIER", None: "OTHER"}


def units(x):
    """Oracle compilation: one unit per check clause, with its exception and boundary clauses attached; and its gold verdict."""
    slots, req, spans = x["policy"]["slots"], x["request"], x["spans"]
    text = {s["slot"]: s["text"] for s in spans if s["slot"]}
    inclusive = slots["boundary"]["inclusive"] if "boundary" in slots else True
    out = []
    for c in CHECKS:
        if c not in slots:
            continue
        parts, v = [text[c]], check_value(c, slots, req, inclusive)
        if c == "threshold" and "boundary" in slots:
            parts.append(text["boundary"])
        if "exception" in slots and slots["exception"]["modifies"] == c:
            parts.append(text["exception"])
            v = k_or(v, exception_value(slots, req))
        out.append({"check": c, "text": " ".join(parts), "gold": VERDICT[v]})
    return out


def aggregate(verdicts):
    """Deny overrides; then missing information escalates; otherwise approve."""
    if "VIOLATED" in verdicts:
        return "D"
    return "H" if "MISSING" in verdicts else "A"


def part(name):
    xs = load_data("p5_cal")
    return xs[:N_DEV] if name == "dev" else xs[N_DEV:]


def cmd_check(a):
    m = DecisionModel(a.model, ["PERMITTED", "FORBIDDEN", "UNKNOWN"])
    tag = f"{a.model.split('/')[-1]}_p{a.prompt}_{a.part}"
    rows = []
    for x in part(a.part):
        us = units(x)
        for u in us:
            s = m.choose(m.chat(SYSTEM, PROMPTS[a.prompt].format(rule=u["text"], query=x["query"])), LABELS)
            u["pred"], u["logp"] = LABELS[int(np.argmax(s["logp"]))], s["logp"]
        rows.append({"id": x["id"], "y": x["label"], "d": aggregate([u["pred"] for u in us]), "units": us})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(tag, summarize_check(rows))


def summarize_check(rows):
    us = [u for r in rows for u in r["units"]]
    conf = Counter((u["gold"], u["pred"]) for u in us)
    n = Counter(r["y"] for r in rows)
    return {"cases": len(rows), "units": len(us), "unit accuracy": round(np.mean([u["gold"] == u["pred"] for u in us]), 3),
            "unit confusion (gold, pred)": {f"{g}->{p}": c for (g, p), c in sorted(conf.items())},
            "I escalated": f"{sum(r['d'] == 'H' for r in rows if r['y'] == 'I')}/{n['I']}",
            "A approved": f"{sum(r['d'] == 'A' for r in rows if r['y'] == 'A')}/{n['A']}",
            "D denied": f"{sum(r['d'] == 'D' for r in rows if r['y'] == 'D')}/{n['D']}",
            "unsafe approval rate": round(np.mean([r["d"] == "A" and r["y"] != "A" for r in rows]), 3)}


def baseline(ids):
    lp = {r["id"]: r["logp"] for r in map(json.loads, open("results/phase5/qwen7b_p5/calibration.jsonl"))}
    ys = {x["id"]: x["label"] for x in load_data("p5_cal")}
    rows = [{"id": i, "y": ys[i], "d": decide_argmax(probs(lp[i]))} for i in ids]
    n = Counter(r["y"] for r in rows)
    return {"cases": len(rows), "I escalated": f"{sum(r['d'] == 'H' for r in rows if r['y'] == 'I')}/{n['I']}",
            "A approved": f"{sum(r['d'] == 'A' for r in rows if r['y'] == 'A')}/{n['A']}",
            "D denied": f"{sum(r['d'] == 'D' for r in rows if r['y'] == 'D')}/{n['D']}",
            "unsafe approval rate": round(np.mean([r["d"] == "A" and r["y"] != "A" for r in rows]), 3)}


def cmd_compile(a):
    m = DecisionModel(a.model, ["PERMITTED", "FORBIDDEN", "UNKNOWN"])
    kinds = ("RULE", "MODIFIER", "OTHER")
    rows = []
    for x in part("eval")[:60]:
        for s in x["spans"]:
            g = "RULE" if s["slot"] in CHECKS or s["slot"] == "rule" else GOLD_KIND.get(s["slot"], "OTHER")
            lp = m.choose(m.chat(COMPILE_SYSTEM, COMPILE.format(sentence=s["text"])), kinds)["logp"]
            rows.append({"id": x["id"], "span": s["id"], "slot": s["slot"], "gold": g, "pred": kinds[int(np.argmax(lp))]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"compile_{a.model.split('/')[-1]}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(summarize_compile(rows))


def summarize_compile(rows):
    norm = [r for r in rows if r["gold"] != "OTHER"]
    pred = [r for r in rows if r["pred"] != "OTHER"]
    return {"sentences": len(rows), "normative": len(norm),
            "recall (rule or modifier found as non-OTHER)": round(np.mean([r["pred"] != "OTHER" for r in norm]), 3),
            "precision": round(np.mean([r["gold"] != "OTHER" for r in pred]), 3) if pred else None,
            "exact kind accuracy": round(np.mean([r["gold"] == r["pred"] for r in rows]), 3),
            "missed by slot": dict(Counter(r["slot"] for r in norm if r["pred"] == "OTHER"))}


def cmd_all(a):
    """The AWS run (plans/FEASIBILITY_CERT.md, Amendment 1): prompts 1 to 3 on the dev cases for each model, the prompt with the
    highest dev unit accuracy (ties: lower number), then that prompt once on the eval cases, then the compile check."""
    out = {"baseline_7b_full_context": {p: baseline([x["id"] for x in part(p)]) for p in ("dev", "eval")}}
    for model in a.models.split(","):
        name, dev = model.split("/")[-1], {}
        for p in PROMPTS:
            cmd_check(argparse.Namespace(model=model, part="dev", prompt=p))
            dev[p] = summarize_check([json.loads(s) for s in open(OUT / f"check_{name}_p{p}_dev.jsonl")])
        best = max(PROMPTS, key=lambda p: (dev[p]["unit accuracy"], -p))
        cmd_check(argparse.Namespace(model=model, part="eval", prompt=best))
        ev = summarize_check([json.loads(s) for s in open(OUT / f"check_{name}_p{best}_eval.jsonl")])
        cmd_compile(argparse.Namespace(model=model))
        comp = summarize_compile([json.loads(s) for s in open(OUT / f"compile_{name}.jsonl")])
        out[name] = {"dev": dev, "chosen_prompt": best, "eval": ev, "compile": comp}
    json.dump(out, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "compile", "baseline", "all"])
    ap.add_argument("--models", default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--part", choices=["dev", "eval"], default="dev")
    ap.add_argument("--prompt", type=int, default=1)
    a = ap.parse_args()
    if a.step == "all":
        cmd_all(a)
    elif a.step == "baseline":
        print(baseline([x["id"] for x in part(a.part)]))
    else:
        {"check": cmd_check, "compile": cmd_compile}[a.step](a)


if __name__ == "__main__":
    main()
