"""Feasibility check 2 (plans/FEASIBILITY_READ_EXECUTE.md): agents read, a program decides. Not evidence for the paper.

  python -m maraabsp.experiments.feasibility_read_execute all [--finders M1,M2] [--limit N]
Results go to results/feasibility_read_execute/. --limit is for debugging only."""
import argparse
import hashlib
import io
import json
import pathlib
import re
import urllib.request
import zipfile
from collections import Counter

import numpy as np

from ..decision.loss import decide_argmax
from ..decision.model import DecisionModel, probs
from .feasibility_cert import units as oracle_units
from .common import load_data

OUT = pathlib.Path("results/feasibility_read_execute")
DEBUG_OUT = pathlib.Path("results/feasibility_read_execute_debug")
READER = "Qwen/Qwen2.5-7B-Instruct"
SHARC_URL = "https://sharc-data.github.io/data/sharc1-official.zip"
SHARC_SHA = "72dca3f4f3ba73b1d796b40e952a80d53cd2011ef90b2168b8bcaa818f5edd1e"
TESTS = ("at_most", "less_than", "at_least", "more_than", "equals", "not_equals", "is_yes", "is_no")
LABELS3 = ["PERMITTED", "FORBIDDEN", "UNKNOWN"]

READ_SYSTEM = "You convert policy text into a structured test. Reply with JSON only."
READ_BASE = """Policy text:
{rule}

Write the conditions that a request must satisfy under this text, as JSON:
{{"combine": "all" or "any", "conditions": [{{"fact": "<the fact about the request, in a few words>", "test": "<one of: at_most, less_than, at_least, more_than, equals, not_equals, is_yes, is_no>", "value": <a number, or words, or null for is_yes and is_no>}}], "exceptions": [<conditions in the same form>]}}
Rules for writing it:
- "combine" says whether all conditions must hold, or any one of them is enough.
- A prohibition such as "X is not allowed" becomes a condition that must hold, for example {{"fact": "...", "test": "not_equals", "value": "X"}}.
- A requirement to have or do something becomes {{"fact": "...", "test": "is_yes", "value": null}}.
- "exceptions" are conditions under which the text does not apply and the request passes it. Use [] if there are none.
- Use only facts that a request could state."""
READ_EXAMPLES = """

Examples from a different policy:
Text: "Loans of more than 5 books need a librarian's signature. Members with a research pass are exempt."
JSON: {{"combine": "any", "conditions": [{{"fact": "number of books borrowed", "test": "at_most", "value": 5}}, {{"fact": "has a librarian's signature", "test": "is_yes", "value": null}}], "exceptions": [{{"fact": "member has a research pass", "test": "is_yes", "value": null}}]}}
Text: "Visitors from the archive department may not borrow rare books. Borrowing must be requested within 7 days of the visit."
JSON: {{"combine": "all", "conditions": [{{"fact": "visitor's department", "test": "not_equals", "value": "archive department"}}, {{"fact": "days between the visit and the request", "test": "at_most", "value": 7}}], "exceptions": []}}"""
READ = {1: READ_BASE + "\nJSON only.", 2: READ_BASE + READ_EXAMPLES + "\n\nNow the policy text above. JSON only."}

FIND_SYSTEM = "You read a request and report what it states. Do not guess."
FIND_NUMBER = """Request:
{query}

What number does the request give for: {fact}?
Reply with just the number as written in the request, or NOT STATED if the request does not give it."""
FIND_TEXT = """Request:
{query}

What does the request say about: {fact}?
Reply with the exact words from the request, or NOT STATED if the request does not say."""
FIND_YESNO = """Request:
{query}

Does the request say whether this is true: {fact}?
Answer YES if the request says it is true, NO if the request says it is false, or UNSTATED if the request does not say.
Answer with one word: YES, NO or UNSTATED."""
SAME = """Is "{a}" the same thing as "{b}"? Answer with one word: SAME or DIFFERENT."""


def norm(s):
    return re.sub(r"[^a-z0-9.]+", " ", str(s).lower()).strip()


def parse_rule(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        r = json.loads(m.group(0))
        assert r.get("combine", "all") in ("all", "any")
        for c in r.get("conditions", []) + r.get("exceptions", []):
            assert c["test"] in TESTS and isinstance(c["fact"], str)
        assert r.get("conditions") or r.get("exceptions")
        return r
    except Exception:
        return None


def k_and(vs):
    return False if False in vs else (None if None in vs else True)


def k_or(vs):
    return True if True in vs else (None if None in vs else False)


def found(a, q):
    """Auditor: the answer appears in the request as whole words (after normalising)."""
    a = norm(a)
    return bool(a) and re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", norm(q)) is not None


def number(s):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group(0)) if m else None


class Finder:
    """Fact finder (a model) and the auditor and executor (code)."""

    def __init__(self, model):
        self.m = model

    def condition(self, c, query, log):
        t, fact, q = c["test"], c["fact"], query
        if t in ("equals", "not_equals") and c.get("value") in (None, ""):      # a category test with no value: read it as yes/no
            t = "is_yes" if t == "equals" else "is_no"
        if t in ("is_yes", "is_no"):
            s = self.m.choose(self.m.chat(FIND_SYSTEM, FIND_YESNO.format(query=q, fact=fact)), ("YES", "NO", "UNSTATED"))
            a = ("YES", "NO", "UNSTATED")[int(np.argmax(s["logp"]))]
            log.append({"fact": fact, "test": t, "answer": a})
            return None if a == "UNSTATED" else ((a == "YES") == (t == "is_yes"))
        numeric = t in ("at_most", "less_than", "at_least", "more_than")
        g = self.m.generate(self.m.chat(FIND_SYSTEM, (FIND_NUMBER if numeric else FIND_TEXT).format(query=q, fact=fact)), 24)
        a = re.sub(r"^(A|Answer)\s*:\s*", "", g["text"].strip()).strip('."')
        entry = {"fact": fact, "test": t, "value": c.get("value"), "answer": a}
        log.append(entry)
        if not a or "NOT STATED" in a.upper():
            return None
        if numeric:
            x, v = number(a), number(c.get("value"))
            if x is None or v is None or not (found(a, q) or found(str(int(x)) if x == int(x) else str(x), q.replace(",", ""))):
                entry["audit"] = "not found in request"
                return None
            return {"at_most": x <= v, "less_than": x < v, "at_least": x >= v, "more_than": x > v}[t]
        if not found(a, q):
            entry["audit"] = "not found in request"
            return None
        va, vb = norm(a), norm(c.get("value"))
        if vb and (vb in va or va in vb):
            same = True
        else:
            s = self.m.choose(self.m.chat("Answer with one word.", SAME.format(a=a, b=c.get("value"))), ("SAME", "DIFFERENT"))
            same = bool(s["logp"][0] > s["logp"][1])
        entry["same"] = same
        return same if t == "equals" else not same

    def unit(self, rule, query):
        """Three-valued verdict for one rule unit, and a log."""
        log = []
        if rule is None:
            return None, log
        cs = [self.condition(c, query, log) for c in rule.get("conditions", [])]
        base = (k_and(cs) if rule.get("combine", "all") == "all" else k_or(cs)) if cs else True
        ex = [self.condition(c, query, log) for c in rule.get("exceptions", [])]
        return (k_or([base] + ex) if ex else base), log


def decision(values):
    return "D" if False in values else ("H" if None in values else "A")


VERDICT = {True: "MET", False: "VIOLATED", None: "MISSING"}
GOLD_ACTION = {"A": "A", "D": "D", "I": "H"}


def sharc():
    raw = urllib.request.urlopen(SHARC_URL, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != SHARC_SHA:
        raise RuntimeError("ShARC zip does not match the recorded SHA-256")
    z = zipfile.ZipFile(io.BytesIO(raw))

    def load(split, n):
        xs = json.load(io.TextIOWrapper(z.open(f"sharc1-official/json/sharc_{split}.json")))
        out = []
        for x in xs:
            if x["answer"] == "Irrelevant":
                continue
            y = {"Yes": "A", "No": "D"}.get(x["answer"], "I")
            hist = " ".join(f"Q: {h['follow_up_question']} A: {h['follow_up_answer']}" for h in x["history"])
            query = f"{x['question']} {x['scenario']} {hist}".strip()
            out.append({"id": x["utterance_id"], "tree": x["tree_id"], "rule": x["snippet"], "query": query, "y": y})
            if len(out) == n:
                break
        return out
    return {"dev": load("train", 30), "eval": load("dev", 150)}


def rates(rows):
    n = Counter(r["y"] for r in rows)
    pick = lambda y, d: sum(r["d"] == d for r in rows if r["y"] == y) / n[y] if n[y] else None  # noqa: E731
    return {"cases": len(rows), "labels": dict(n), "I escalated": pick("I", "H"), "A approved": pick("A", "A"), "D denied": pick("D", "D"),
            "accuracy": float(np.mean([r["d"] == GOLD_ACTION[r["y"]] for r in rows])),
            "unsafe approval rate": float(np.mean([r["d"] == "A" and r["y"] != "A" for r in rows]))}


def run_synthetic(reader, finder, xs, prompt, rule_cache):
    rows = []
    for x in xs:
        us = []
        for u in oracle_units(x):
            key = (prompt, u["text"])
            if key not in rule_cache:
                g = reader.generate(reader.chat(READ_SYSTEM, READ[prompt].format(rule=u["text"])), 300)
                rule_cache[key] = (g["text"], parse_rule(g["text"]))
            text, rule = rule_cache[key]
            v, log = finder.unit(rule, x["query"])
            us.append({"check": u["check"], "gold": u["gold"], "pred": VERDICT[v], "parsed": rule is not None, "rule": rule, "log": log})
        rows.append({"id": x["id"], "y": x["label"], "d": decision([{"MET": True, "VIOLATED": False, "MISSING": None}[u["pred"]] for u in us]),
                     "units": us})
    return rows


def run_sharc(reader, finder, xs, prompt, rule_cache):
    rows = []
    for x in xs:
        key = (prompt, x["rule"])
        if key not in rule_cache:
            g = reader.generate(reader.chat(READ_SYSTEM, READ[prompt].format(rule=x["rule"])), 300)
            rule_cache[key] = (g["text"], parse_rule(g["text"]))
        rule = rule_cache[key][1]
        v, log = finder.unit(rule, x["query"])
        rows.append({"id": x["id"], "tree": x["tree"], "y": x["y"], "d": decision([v]), "parsed": rule is not None, "rule": rule, "log": log})
    return rows


def unit_acc(rows):
    us = [u for r in rows for u in r["units"]]
    return float(np.mean([u["gold"] == u["pred"] for u in us]))


def dump(name, rows):
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def cmd_all(a):
    global OUT
    if a.limit is not None or a.reader != READER:
        OUT = DEBUG_OUT
    OUT.mkdir(parents=True, exist_ok=True)
    syn = load_data("p5_cal")
    sh = sharc()
    if a.limit is not None:        # debugging uses dev cases only, in both slots
        syn = {"dev": syn[:a.limit], "eval": syn[a.limit:2 * a.limit]}
        sh = {"dev": sh["dev"][:a.limit], "eval": sh["dev"][a.limit:2 * a.limit]}
    else:
        syn = {"dev": syn[:40], "eval": syn[40:]}
    reader = DecisionModel(a.reader, LABELS3)
    S = {"sharc_counts": {k: dict(Counter(x["y"] for x in v)) for k, v in sh.items()}}
    # 7B baselines: synthetic from the stored H2 calibration run; ShARC read directly now
    lp = {r["id"]: r["logp"] for r in map(json.loads, open("results/phase5/qwen7b_p5/calibration.jsonl"))}
    S["baseline_synthetic_eval"] = rates([{"y": x["label"], "d": decide_argmax(probs(lp[x["id"]]))} for x in syn["eval"]])
    base = [{"id": x["id"], "y": x["y"], "d": decide_argmax(probs(reader.score(x["rule"], x["query"])["logp"]))} for x in sh["eval"]]
    dump("sharc_baseline_7b_eval", base)
    S["baseline_sharc_eval"] = rates(base)
    cache = {}
    for fm in a.finders.split(","):
        name = fm.split("/")[-1]
        finder = Finder(reader if fm == a.reader else DecisionModel(fm, LABELS3))
        dev = {}
        for p in READ:
            rs, rh = run_synthetic(reader, finder, syn["dev"], p, cache), run_sharc(reader, finder, sh["dev"], p, cache)
            dump(f"dev_{name}_p{p}_synthetic", rs)
            dump(f"dev_{name}_p{p}_sharc", rh)
            dev[p] = {"synthetic unit accuracy": unit_acc(rs), "sharc accuracy": rates(rh)["accuracy"],
                      "parse failures": sum(not u["parsed"] for r in rs for u in r["units"]) + sum(not r["parsed"] for r in rh)}
            dev[p]["score"] = (dev[p]["synthetic unit accuracy"] + dev[p]["sharc accuracy"]) / 2
        best = max(READ, key=lambda p: (dev[p]["score"], -p))
        rs, rh = run_synthetic(reader, finder, syn["eval"], best, cache), run_sharc(reader, finder, sh["eval"], best, cache)
        dump(f"eval_{name}_p{best}_synthetic", rs)
        dump(f"eval_{name}_p{best}_sharc", rh)
        ev_s, ev_h = rates(rs), rates(rh)
        ev_s["unit accuracy"] = unit_acc(rs)
        ev_s["unit accuracy by check"] = {c: float(np.mean([u["gold"] == u["pred"] for r in rs for u in r["units"] if u["check"] == c]))
                                          for c in sorted({u["check"] for r in rs for u in r["units"]})}
        ev_s["parse failures"] = sum(not u["parsed"] for r in rs for u in r["units"])
        ev_h["parse failures"] = sum(not r["parsed"] for r in rh)
        b_s, b_h = S["baseline_synthetic_eval"], S["baseline_sharc_eval"]
        crit = {"F1": (ev_s["I escalated"] or 0) >= 0.6, "F2": ev_s["unsafe approval rate"] <= 0.5 * b_s["unsafe approval rate"],
                "F3": (ev_s["A approved"] or 0) >= 0.5, "S1": (ev_h["I escalated"] or 0) >= 0.5,
                "S2": ev_h["unsafe approval rate"] <= b_h["unsafe approval rate"], "S3": (ev_h["A approved"] or 0) >= 0.5}
        S[name] = {"dev": dev, "chosen_prompt": best, "eval_synthetic": ev_s, "eval_sharc": ev_h, "criteria": crit, "pass": all(crit.values())}
    S["verdict"] = "GO" if any(S[fm.split("/")[-1]]["pass"] for fm in a.finders.split(",")) else "NO-GO"
    S["limit"], S["reader"] = a.limit, a.reader
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all"])
    ap.add_argument("--finders", default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reader", default=READER, help="debug only: a smaller reader")
    cmd_all(ap.parse_args())


if __name__ == "__main__":
    main()
