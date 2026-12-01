"""Phase 6 (PHASE6_PLAN.md): Decide-Challenge, Chain of Agents and the baselines, on long policies.

  calibrate --model dev|main --tag TAG [--limit N]   p6_cal: full context, and the full chain (B6)
  fit       --tag TAG                                both temperatures -> frozen/temperatures.json
  devcheck  --model dev|main --tag TAG [--limit N]   every method on p6_dev; saves technical fields only
  test      --model main --tag TAG                   p6_test, once, from the committed freeze
Results go to results/phase6/TAG/. --limit is only for debugging."""
import argparse
import json
import pathlib
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

from ..acquisition import controller as ctl
from ..acquisition.env import Cost, public_view
from ..acquisition.utility import Utility, vector
from ..agents import chain_of_agents as coa
from ..agents import decide_challenge as dc
from ..compression import evidence as ev
from ..decision.loss import decide, loss_matrix
from ..decision.model import fit_temperature, nll, probs
from .common import load_cfg, load_data, write_jsonl
from .phase5 import Tools, cluster, meta_for, word_method

ROOT = pathlib.Path("results/phase6")
P5_FROZEN = pathlib.Path("results/phase5/qwen7b_p5/frozen")
ESC, FULL, ABSP, P1, P2 = "Always escalate", "Full context (B0)", "ABSP (B2)", "P1 (no challengers)", "P2 (frozen from H2)"
DC, B6, ORACLE, ORACLE_E0 = "Decide-Challenge", "Chain of Agents (B6)", "Oracle (gold labels)", "Oracle on E0 (gold labels)"


def learned_frozen(U, L, p5, T5):
    """P2's chooser as frozen for H2: its features use the H2 temperature T5."""
    def choose(env, E, p, cands, t):
        q = probs(env.score(E)["logp"], T5)
        u = U.predict(np.stack([vector(q, L, env.features(E, a), U.use_edges) for a in cands]))
        u = u - p5["lambda"] * np.array([a.cost for a in cands])
        best = int(np.argmax(u))
        return cands[best] if u[best] > p5["epsilon"] else None
    return choose


def evaluate(tools, x, T, T6, U, T5):
    """Every method on one case. Labels are only copied to the output. Gold spans are used only by the two oracles."""
    cfg, p5, c6, model = tools.cfg, tools.p5, tools.cfg["phase6"], tools.model
    L, r = loss_matrix(**cfg["loss"]["default"]), c6["ratio"]
    prep = tools.prepare(x)
    proxy, plat = prep[2], prep[3]
    base = {"id": x["id"], "cluster": cluster(x), "family": x["family"], "length": x["length"],
            "words": len(x["context"].split()), "y": x["label"]}
    rows = []

    def add(method, d, logp, cost, temp=T, **extra):
        rows.append({**base, "method": method, "d": d, "logp": logp, "temperature": temp, "disputed": False,
                     "cost": asdict(cost), "view_a": cost.view_a(), "view_b": cost.view_b(), **extra})

    add(ESC, "H", None, Cost())
    d, s, c = word_method(tools, x, ev.full_masks(x), T, L)
    add(FULL, d, s["logp"], c)
    masks, _ = tools.absp.compress(x, r)
    d, s, c = word_method(tools, x, masks, T, L, proxy, None, plat)
    add(ABSP, d, s["logp"], c)
    gold = [i for i in x["gold_critical"] if i in ev.not_verbatim(masks)]
    d, s, c = word_method(tools, x, ev.restore(masks, gold), T, L, proxy, None, plat)
    add(ORACLE, d, s["logp"], c, restored=gold)

    env = tools.env(x, r, prep)
    E0 = sorted(env.sel.ids)
    info = {"E0": E0, "overrun": env.sel.overrun, "B0_words": env.B0, "budget_used": env.sel.budget_used}
    gold = [i for i in x["gold_critical"] if i not in E0]
    d, s, c = word_method(tools, x, ev.from_spans(x, E0 + gold), T, L, proxy, prep[0], plat)
    add(ORACLE_E0, d, s["logp"], c, restored=gold)
    res = ctl.run(env, ctl.never, T, L)
    add(P1, res.d, res.logp, res.cost, **info)
    res = ctl.run(env, learned_frozen(U, L, p5, T5), T, L)
    add(P2, res.d, res.logp, res.cost, steps=res.steps, actions=res.actions, **info)
    q = dc.run(env, model, T, L, c6)
    rows.append({**base, "method": DC, "d": q.d, "logp": q.logp, "temperature": T, "disputed": q.disputed,
                 "cost": asdict(q.cost), "view_a": q.cost.view_a(), "view_b": q.cost.view_b(), **info, "d0": q.d0, "d1": q.d1,
                 "logp0": q.logp0, "E": sorted(q.E), "flagged": q.flagged, "challengers": q.challengers})
    b = coa.run(public_view(x), model, cfg["decision"]["labels"], c6)
    add(B6, decide(probs(b.logp, T6), L), b.logp, b.cost, temp=T6, notes=b.notes, capped=b.capped)
    return rows


def cmd_calibrate(args, cfg, out):
    if (out / "calibration_meta.json").exists():
        sys.exit("calibration already exists for this tag")
    tools, rows = Tools(cfg, args.model), []
    for x in tqdm(load_data("p6_cal")[:args.limit], desc="cal", mininterval=30):
        s = tools.model.score(ev.render(x, ev.full_masks(x)), x["query"])
        b = coa.run(public_view(x), tools.model, cfg["decision"]["labels"], cfg["phase6"])
        rows.append({"id": x["id"], "y": x["label"], "logp_full": s["logp"], "logp_b6": b.logp, "full_tokens": s["tokens"],
                     "full_latency": s["latency"], "notes": b.notes, "capped": b.capped, "b6_cost": asdict(b.cost)})
    write_jsonl(out / "calibration.jsonl", rows)
    json.dump(meta_for(args, tools), open(out / "calibration_meta.json", "w"), indent=1)
    print(len(rows), "calibration rows")


def cmd_fit(args, cfg, out):
    fz = out / "frozen"
    if (fz / "temperatures.json").exists():
        sys.exit("the temperatures for this tag are already frozen")
    rows = [json.loads(line) for line in open(out / "calibration.jsonl")]
    ys = [r["y"] for r in rows]
    s = {"n": len(rows), "labels": {y: ys.count(y) for y in "ADI"}, "calibration_meta": json.load(open(out / "calibration_meta.json"))}
    for name, key in (("full", "logp_full"), ("b6", "logp_b6")):
        lp = [r[key] for r in rows]
        T = fit_temperature(lp, ys)
        s[name] = {"temperature": T, "nll_T1": nll(lp, ys, 1.0), "nll": nll(lp, ys, T)}
    fz.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(fz / "temperatures.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "calibration_meta"}, indent=1))


def load_frozen(out):
    t = json.load(open(out / "frozen" / "temperatures.json"))
    T5 = json.load(open(P5_FROZEN / "summary.json"))["temperature"]
    return t["full"]["temperature"], t["b6"]["temperature"], Utility.load(P5_FROZEN / "utility_default.json"), T5


def cmd_devcheck(args, cfg, out):
    """Technical checks only. Decisions, labels and probabilities are not saved."""
    if (out / "devcheck.json").exists():
        sys.exit("the dev check already exists for this tag")
    T, T6, U, T5 = load_frozen(out)
    tools, tech, t0 = Tools(cfg, args.model), [], time.time()
    data = load_data("p6_dev")[:args.limit]
    for x in tqdm(data, desc="devcheck", mininterval=30):
        t1 = time.time()
        rows = {r["method"]: r for r in evaluate(tools, x, T, T6, U, T5)}
        d, b = rows[DC], rows[B6]
        tech.append({"id": x["id"], "words": rows[FULL]["words"], "wall_seconds": time.time() - t1,
                     "challengers": len(d["challengers"]), "invalid_ids": sum(c["invalid_ids"] for c in d["challengers"]),
                     "challenger_caps": sum(c["hit_cap"] for c in d["challengers"]),
                     "unparsed_outputs": sum(not c["flags"] and "none" not in c["output"].lower() for c in d["challengers"]),
                     "workers": len(b["notes"]), "notes_at_cap": b["capped"],
                     "calls": {m: r["cost"]["calls"] + r["cost"]["agent_calls"] for m, r in rows.items()},
                     "latency": {m: sum(v for k, v in r["cost"].items() if k.endswith("latency")) for m, r in rows.items()},
                     "max_prompt_tokens": rows[FULL]["cost"]["decision_tokens"]})
    s = {"meta": meta_for(args, tools), "seconds_total": time.time() - t0, "cases": tech}
    if tools.model.device == "cuda":
        import torch
        s["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(s, open(out / "devcheck.json", "w"), indent=1)
    print(f"{len(tech)} cases; {np.mean([t['wall_seconds'] for t in tech]):.1f} s per case; unparsed challenger outputs "
          f"{sum(t['unparsed_outputs'] for t in tech)}/{sum(t['challengers'] for t in tech)}; challenger caps "
          f"{sum(t['challenger_caps'] for t in tech)}; invalid IDs {sum(t['invalid_ids'] for t in tech)}; notes at cap "
          f"{sum(t['notes_at_cap'] for t in tech)}/{sum(t['workers'] for t in tech)}; peak GPU {s.get('peak_gpu_gb')}")


def check_test_allowed(args, out):
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True)
    problems = []
    if args.model != "main" or args.limit is not None:
        problems.append("the test needs --model main and no --limit")
    if list(ROOT.glob("*/test.jsonl")):
        problems.append("test results already exist")
    for p in (out / "frozen" / "temperatures.json", P5_FROZEN / "utility_default.json", P5_FROZEN / "summary.json", pathlib.Path("PHASE6_PLAN.md")):
        if git("ls-files", "--error-unmatch", str(p)).returncode or git("diff", "--quiet", "HEAD", "--", str(p)).returncode:
            problems.append(f"{p} is not committed")
    if git("status", "--porcelain", "--", ".", ":(exclude)results").stdout.strip():
        problems.append("there are uncommitted changes outside results/")
    try:
        m = json.load(open(out / "frozen" / "temperatures.json"))["calibration_meta"]
        if m["limit"] is not None or m["device"] != "cuda" or "7B" not in m["model"]:
            problems.append("the temperatures were not fitted on full 7B calibration data")
    except FileNotFoundError:
        pass
    if problems:
        sys.exit("TEST RUN REFUSED: " + "; ".join(problems))


def cmd_test(args, cfg, out):
    check_test_allowed(args, out)
    T, T6, U, T5 = load_frozen(out)
    tools, rows = Tools(cfg, args.model), []
    meta = {**meta_for(args, tools), "temperature": T, "temperature_b6": T6, "temperature_p2_features": T5}
    for x in tqdm(load_data("p6_test"), desc="test", mininterval=30):
        rows += evaluate(tools, x, T, T6, U, T5)
    json.dump({**meta, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(out / "test_meta.json", "w"), indent=1)
    write_jsonl(out / "test.jsonl", rows)
    print(len(rows), "test rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calibrate", "fit", "devcheck", "test"])
    ap.add_argument("--model", choices=["dev", "main"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    out = ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    {"calibrate": cmd_calibrate, "fit": cmd_fit, "devcheck": cmd_devcheck, "test": cmd_test}[args.step](args, load_cfg(), out)


if __name__ == "__main__":
    main()
