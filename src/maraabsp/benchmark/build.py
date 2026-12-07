"""Generate the benchmark. Usage: python -m maraabsp.benchmark.build [--config configs/default.yaml]"""
import argparse
import copy
import json
import pathlib
import random
import re
from collections import Counter

import yaml

from .rules import critical_slots, dependency_edges, f_star, minimal_literal, minimal_sufficient
from .templates import FAMILIES, NEW_FAMILIES, PHRASES, SPLITS, TARGET, distractors, long_distractors

CATEGORY = {"rule": "rule", "threshold": "threshold", "boundary": "threshold", "exception": "exception",
            "prerequisite": "prerequisite", "authorization": "authorization", "temporal": "temporal",
            "negation": "negation", "conjunctive": "conjunctive"}
ALL_FACTS = ("amount", "status", "prereq", "approver", "days", "group", "doc1", "doc2")


def make_policy(rng, family, pset):
    f = FAMILIES[family]
    slots = {"rule": {}, "threshold": {"limit": rng.choice(f["limits"])}}
    if rng.random() < 0.5:
        slots["boundary"] = {"inclusive": rng.random() < 0.5}
    extra = rng.sample(["prerequisite", "authorization", "temporal", "negation", "conjunctive"], rng.choice([2, 3]))
    for e in extra:
        slots[e] = {"prerequisite": lambda: {"prereq": rng.choice(f["prereqs"])},
                    "authorization": lambda: {"role": rng.choice(f["roles"])},
                    "temporal": lambda: {"days": rng.choice([7, 14, 30, 60])},
                    "negation": lambda: {"group": rng.choice(f["groups"])},
                    "conjunctive": lambda: dict(zip(("doc1", "doc2"), rng.choice(f["docs"])))}[e]()
    if rng.random() < 0.75:
        target = rng.choice([t for t in ("threshold", "prerequisite", "temporal") if t in slots])
        slots["exception"] = {"modifies": target, "status": rng.choice(f["statuses"])}
    style = {s: rng.randrange(len(PHRASES[pset][s])) for s in slots}
    return {"family": family, "phrase_set": pset, "slots": slots, "style": style}


def satisfying_request(rng, policy):
    """Facts that meet every check without using the exception."""
    s, f, req = policy["slots"], FAMILIES[policy["family"]], {}
    req["amount"] = max(1, int(s["threshold"]["limit"] * rng.choice([0.4, 0.6, 0.8])))
    if "prerequisite" in s:
        req["prereq"] = True
    if "authorization" in s:
        req["approver"] = s["authorization"]["role"]
    if "temporal" in s:
        req["days"] = max(1, s["temporal"]["days"] - rng.choice([1, 3, 5]))
    if "negation" in s:
        req["group"] = "regular staff member"
    if "conjunctive" in s:
        req["doc1"] = req["doc2"] = True
    if "exception" in s:
        req["status"] = rng.choice(["routine"] + [x for x in f["statuses"] if x != s["exception"]["status"]])
    return req


def violate(rng, policy, req, check):
    s, f = policy["slots"], FAMILIES[policy["family"]]
    if check == "threshold":
        lim = s["threshold"]["limit"]
        at_limit = "boundary" in s and not s["boundary"]["inclusive"] and rng.random() < 0.5
        req["amount"] = lim if at_limit else int(lim * rng.choice([1.25, 1.5])) + 1
    elif check == "prerequisite":
        req["prereq"] = False
    elif check == "authorization":
        req["approver"] = next(r for r in f["roles"] if r != s["authorization"]["role"])
    elif check == "temporal":
        req["days"] = s["temporal"]["days"] + rng.choice([2, 5, 9])
    elif check == "negation":
        req["group"] = s["negation"]["group"]
    elif check == "conjunctive":
        req[rng.choice(["doc1", "doc2"])] = False


FACT_OF = {"threshold": "amount", "prerequisite": "prereq", "authorization": "approver",
           "temporal": "days", "negation": "group", "conjunctive": "doc2"}


def make_request(rng, policy, scenario):
    s, req = policy["slots"], satisfying_request(rng, policy)
    checks = [c for c in FACT_OF if c in s]
    if scenario == "A_exception":
        violate(rng, policy, req, s["exception"]["modifies"])
        req["status"] = s["exception"]["status"]
    elif scenario == "D":
        violate(rng, policy, req, rng.choice(checks))
    elif scenario == "I":
        c = rng.choice(checks)
        req[FACT_OF[c]] = None
        if "exception" in s and s["exception"]["modifies"] == c:
            req["status"] = "routine"
    return req


def counterfactual(rng, policy, req, kind):
    """Change exactly one threshold / exception / negation / authorization element, or return None."""
    p, r = copy.deepcopy(policy), dict(req)
    s, f = p["slots"], FAMILIES[p["family"]]
    if kind == "threshold":
        a, lim = r.get("amount"), s["threshold"]["limit"]
        if a is None:
            return None
        s["threshold"]["limit"] = max(1, a // 2) if a < lim else a * 2
    elif kind == "exception" and "exception" in s:
        s["exception"]["status"] = next(x for x in f["statuses"] if x != s["exception"]["status"])
    elif kind == "negation" and "negation" in s:
        s["negation"]["group"] = next(x for x in f["groups"] if x != s["negation"]["group"])
    elif kind == "authorization" and "authorization" in s:
        right = s["authorization"]["role"]
        r["approver"] = next(x for x in f["roles"] if x != right) if r.get("approver") == right else right
    else:
        return None
    return (p, r) if f_star(p, r) != f_star(policy, req) else None


def fix_articles(text):
    return re.sub(r"\b([Aa]) (?=[aeiouAEIOU])", r"\1n ", text)


def render_slot(policy, slot):
    f, pset, s = FAMILIES[policy["family"]], policy["phrase_set"], policy["slots"]
    v = {**f, **s[slot]}
    if slot == "exception":
        prereq = s.get("prerequisite", {}).get("prereq", "")
        v["target"] = TARGET[pset][s["exception"]["modifies"]].format(qty=f["qty"], prereq=prereq)
    if slot == "boundary":
        inc = s["boundary"]["inclusive"]
        v["incl_dev"] = "within" if inc else "over"
        v["incl_test"] = "inside" if inc else "outside"
        v["incl_test3"] = "allowed" if inc else "too much"
        v["incl_test2"] = "fine" if inc else "going over"
        v["incl_dev2"] = "acceptable" if inc else "too high"
    text = PHRASES[pset][slot][policy["style"][slot]].format(**v)
    text = fix_articles(text)
    return text[0].upper() + text[1:]


def render_request(policy, req):
    s, f = policy["slots"], FAMILIES[policy["family"]]
    out = [f"A requester makes a {f['item']}."]
    if req.get("amount") is not None:
        out.append(f"The {f['qty']} is {req['amount']} {f['unit']}.")
    if req.get("status") is not None:
        out.append(f"The case category is {req['status']}.")
    if req.get("prereq") is not None:
        out.append(f"The requester has {'' if req['prereq'] else 'not '}provided {s['prerequisite']['prereq']}.")
    if req.get("approver") is not None:
        out.append(f"The only approval given is from the {req['approver']}.")
    if req.get("days") is not None:
        out.append(f"It was submitted {req['days']} days after {f['event']}.")
    if req.get("group") is not None:
        out.append(f"The requester's category is {req['group']}.")
    for d in ("doc1", "doc2"):
        if req.get(d) is not None:
            out.append(f"The file {'includes' if req[d] else 'does not include'} {s['conjunctive'][d]}.")
    return fix_articles(" ".join(out))


def layout(rng, policy, n_distract):
    """Clause order: the rule first; other clauses and distractors shuffled.
    Returns a list of ('slot', name) or ('text', neutral clause)."""
    rest = [("slot", n) for n in policy["slots"] if n != "rule"]
    rest += [("text", t) for t in distractors(rng, n_distract, policy["phrase_set"])]
    rng.shuffle(rest)
    return [("slot", "rule")] + rest


def build_instance(iid, split, policy, req, order, length, scenario, pair_id=None, cf_kind=None):
    spans, context, slot_id = [], "", {}
    for i, (kind, val) in enumerate(order):
        text = render_slot(policy, val) if kind == "slot" else val
        if context:
            context += "\n"
        start = len(context)
        context += text
        slot = val if kind == "slot" else None
        if slot:
            slot_id[slot] = i
        spans.append({"id": i, "start": start, "end": len(context), "text": text, "slot": slot,
                      "category": CATEGORY[slot] if slot else "neutral"})
    return {"id": iid, "split": split, "family": policy["family"], "phrase_set": policy["phrase_set"],
            "length": length, "scenario": scenario, "pair_id": pair_id, "cf_kind": cf_kind,
            "context": context, "query": render_request(policy, req), "spans": spans,
            "edges": [[slot_id[a], slot_id[b]] for a, b in dependency_edges(policy)],
            "gold_minimal": sorted(slot_id[n] for n in minimal_sufficient(policy, req)),
            "gold_minimal_literal": sorted(slot_id[n] for n in minimal_literal(policy, req)),
            "gold_critical": sorted(slot_id[n] for n in critical_slots(policy, req)),
            "label": f_star(policy, req), "policy": policy, "request": req}


def generate(n, families_by_split, seed, n_distract, prefix, pset=None):
    """About n instances, as counterfactual pairs where one exists. Instances are spread evenly over families."""
    rng = random.Random(seed)
    fams = [(sp, fm) for sp, fl in families_by_split.items() for fm in fl]
    lengths, out, k = list(n_distract), [], 0
    while len(out) < n:
        split, family = fams[k % len(fams)]
        # KNOWN FLAW, kept so registered data stay reproducible: with 8 families, (rnd + k) % 6 gives each
        # family only one or two scenario types (the calibration family gets D only). generate_crossed() fixes it.
        rnd = k // len(fams)
        length = lengths[rnd % len(lengths)]
        scenario = ["A", "D", "A_exception", "I", "D", "I"][(rnd + k) % 6]
        k += 1
        policy = make_policy(rng, family, pset or ("test2" if split == "test" else "dev"))
        while scenario == "A_exception" and "exception" not in policy["slots"]:
            policy = make_policy(rng, family, policy["phrase_set"])
        req = make_request(rng, policy, scenario)
        order = layout(rng, policy, n_distract[length])
        base = f"{prefix}-{k:05d}"
        kinds = ["threshold", "exception", "negation", "authorization"]
        rng.shuffle(kinds)
        cf = next(((kd, c) for kd in kinds if (c := counterfactual(rng, policy, req, kd))), None)
        pid = base if cf and len(out) + 2 <= n else None
        out.append(build_instance(base + "a", split, policy, req, order, length, scenario, pid))
        if pid:
            kd, (p2, r2) = cf
            out.append(build_instance(base + "b", split, p2, r2, order, length, "counterfactual", pid, kd))
    return out


def generate_crossed(families, psets, reps, seed, n_distract, prefix, split):
    """Phase 5 data: `reps` base instances for every family x phrase set x length x scenario cell, in random
    order, each with a counterfactual where one exists. No scenario is tied to a family, length or phrasing."""
    rng = random.Random(seed)
    cells = [(f, p, ln, sc) for f in families for p in psets for ln in n_distract
             for sc in ("A", "A_exception", "D", "I") for _ in range(reps)]
    rng.shuffle(cells)
    out = []
    for k, (family, pset, length, scenario) in enumerate(cells, 1):
        policy = make_policy(rng, family, pset)
        while scenario == "A_exception" and "exception" not in policy["slots"]:
            policy = make_policy(rng, family, pset)
        req = make_request(rng, policy, scenario)
        order = layout(rng, policy, n_distract[length])
        base = f"{prefix}-{k:05d}"
        kinds = ["threshold", "exception", "negation", "authorization"]
        rng.shuffle(kinds)
        cf = next(((kd, c) for kd in kinds if (c := counterfactual(rng, policy, req, kd))), None)
        pid = base if cf else None
        out.append(build_instance(base + "a", split, policy, req, order, length, scenario, pid))
        if cf:
            kd, (p2, r2) = cf
            out.append(build_instance(base + "b", split, p2, r2, order, length, "counterfactual", pid, kd))
    return out


def generate_long(families, pset, targets, reps, seed, n_short, prefix="x1", counterfactuals=True):
    """X1: every family x target length x scenario cell, as two matched data sets. Each long case has a short
    control with the same id, policy rules, request and counterfactual, so only the clauses around them differ.
    The long policy has its target number of words, plus at most one clause."""
    rng = random.Random(seed)
    cells = [(f, t, sc) for f in families for t in targets for sc in ("A", "A_exception", "D", "I") for _ in range(reps)]
    rng.shuffle(cells)
    long_set, short_set = [], []
    for k, (family, target, scenario) in enumerate(cells, 1):
        policy = make_policy(rng, family, pset)
        while scenario == "A_exception" and "exception" not in policy["slots"]:
            policy = make_policy(rng, family, pset)
        req = make_request(rng, policy, scenario)
        rules = sum(len(render_slot(policy, n).split()) for n in policy["slots"])
        kinds = ["threshold", "exception", "negation", "authorization"]
        rng.shuffle(kinds)
        cf = next(((kd, c) for kd in kinds if (c := counterfactual(rng, policy, req, kd))), None) if counterfactuals else None
        base = f"{prefix}-{k:05d}"
        pid = base if cf else None
        for out, texts, length in ((long_set, long_distractors(rng, target - rules, pset), f"words_{target}"),
                                   (short_set, distractors(rng, n_short, pset), "short_control")):
            rest = [("slot", n) for n in policy["slots"] if n != "rule"] + [("text", t) for t in texts]
            rng.shuffle(rest)
            order = [("slot", "rule")] + rest
            out.append(build_instance(base + "a", prefix, policy, req, order, length, scenario, pid))
            if cf:
                kd, (p2, r2) = cf
                out.append(build_instance(base + "b", prefix, p2, r2, order, length, "counterfactual", pid, kd))
    return long_set, short_set


def select_confirm(main_set, n, seed):
    """Pre-registered H1 re-test sample (PREREGISTRATION.md): every dev instance, then whole train
    clusters (a counterfactual pair, or a single instance) in a seeded random order, up to n in total."""
    out = [x for x in main_set if x["split"] == "dev"]
    clusters = {}
    for x in main_set:
        if x["split"] == "train":
            clusters.setdefault(x["pair_id"] or x["id"], []).append(x)
    keys = sorted(clusters)
    random.Random(seed).shuffle(keys)
    for k in keys:
        if len(out) + len(clusters[k]) <= n:
            out += clusters[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    b, seed = cfg["benchmark"], cfg["seed"]
    # Pilot: train + dev families only, so the test families stay unseen.
    pilot = generate(b["n_pilot"], {k: SPLITS[k] for k in ("train", "dev")}, seed, b["distractors"], "pilot")
    main_set = generate(b["n_main"], SPLITS, seed + 1, b["distractors"], "main")
    # Extractor development: dev2 phrasings, train and dev families only.
    ext = generate(b["n_extractor"], {k: SPLITS[k] for k in ("train", "dev")}, seed + 2, b["distractors"], "extdev", "dev2")
    # Fresh extractor test set: test2 phrasings, test families only.
    ext_test = generate(b["n_extractor"], {"test": SPLITS["test"]}, seed + 3, b["distractors"], "exttest")
    confirm = select_confirm(main_set, b["n_confirm"], seed + 10)
    # Phase 5 (PHASE5_PLAN.md): (families from split, phrase sets, repetitions per cell, seed offset)
    p5 = {f"p5_{nm}": generate_crossed(SPLITS[sp], ps, reps, seed + off, b["distractors"], f"p5{nm}", sp)
          for nm, (sp, ps, reps, off) in {"train": ("train", ("dev", "dev2"), 3, 21), "dev": ("dev", ("dev", "dev2"), 3, 22),
                                          "cal": ("calibration", ("dev", "dev2"), 6, 23),
                                          "test": ("test", ("test2",), 6, 24)}.items()}
    # Exploratory studies, designed after the H2 results were seen (see plans/)
    x1_long, x1_short = generate_long(SPLITS["test"], "test2", b["x1_targets"], b["x1_reps"], seed + 41, b["x1_short"])
    new = list(NEW_FAMILIES)
    # Phase 6 (PHASE6_PLAN.md): long policies. The test uses the two new families; their short controls are not used.
    p6 = {f"p6_{nm}": generate_long(fams, ps, b["x1_targets"], reps, seed + off, b["x1_short"], f"p6{nm}", cf)[0]
          for nm, fams, ps, reps, off, cf in (("test", new, "test3", b["p6_test_reps"], 61, True),
                                              ("cal", SPLITS["calibration"], "dev2", b["p6_cal_reps"], 62, False),
                                              ("dev", SPLITS["dev"], "dev2", b["p6_dev_reps"], 63, False))}
    extra = {**p6, "x1_long": x1_long, "x1_short": x1_short,
             "x3_new": generate_crossed(new, ("test3",), b["x3_reps"], seed + 43, b["distractors"], "x3", "x3"),
             "x4_test": generate_crossed(new, ("test3",), b["x4_reps"], seed + 44, b["distractors"], "x4", "x4"),
             # H3b (PHASE6B_PLAN.md): the H2 test's generator and settings, with a new seed
             "h3b_test": generate_crossed(SPLITS["test"], ("test2",), b["h3b_test_reps"], seed + 71, b["distractors"], "h3b", "test"),
             # MA-ABSP final study (plans/MA_ABSP_STUDY.md): long policies, test families, a new seed
             "mab_policy": generate_long(SPLITS["test"], "test2", b["x1_targets"], b["mab_policy_reps"], seed + 81, b["x1_short"], "mab")[0],
             # MA-ABSP study 2 (plans/MA_ABSP_STUDY2.md): the same generator and settings, a new seed
             "mab_policy2": generate_long(SPLITS["test"], "test2", b["x1_targets"], b["mab_policy_reps"], seed + 91, b["x1_short"], "mab2")[0],
             # MA-ABSP study 3 (plans/MA_ABSP_STUDY3.md): the same generator and settings, a new seed
             "mab_policy3": generate_long(SPLITS["test"], "test2", b["x1_targets"], b["mab_policy_reps"], seed + 101, b["x1_short"], "mab3")[0]}
    for name, rows in (*extra.items(), *p5.items(), ("pilot", pilot), ("main", main_set), ("confirm", confirm), ("extractor_dev", ext), ("extractor_test", ext_test)):
        path = pathlib.Path("data") / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)      # git does not keep the empty data/ folder
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path}: {len(rows)} instances, {path.stat().st_size / 1e6:.1f} MB")
        for key in ("split", "label", "length", "scenario", "cf_kind"):
            print("  ", key, dict(Counter(str(r[key]) for r in rows)))
        words = sorted(len(r["context"].split()) for r in rows)
        print("   context words min/median/max", words[0], words[len(words) // 2], words[-1])


if __name__ == "__main__":
    main()
